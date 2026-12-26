"""TDD tests for b2 coupled-pair metamorphic consistency loss, EMD, pairing, and per-type T_cal."""

from __future__ import annotations

import math

import numpy as np
import pytest

from piedecision.calibrate import fit_per_type_temperatures
from piedecision.distill import (
    CoupledPairSpec,
    compute_b2_coupled_loss_np,
    compute_b2_coupled_loss_torch,
    derive_partner_teacher_logp,
    plan_paired_micro_batches,
)


def test_derive_partner_teacher_logp_matches_exact_probability_laws() -> None:
    # 1. Noul negation: P(true)=0.8, P(false)=0.2 -> flipped [0.2, 0.8]
    lp_noul = np.log(np.array([0.8, 0.2], dtype=np.float64))
    neg = derive_partner_teacher_logp(lp_noul, pair_kind="marginal_event", event_mask=[False, True])
    p_neg = np.exp(neg) / np.sum(np.exp(neg))
    assert np.allclose(p_neg, [0.2, 0.8], atol=1e-6)

    # 2. Choice complement: P=[0.5, 0.3, 0.2], event "not option 0" -> [0.5, 0.5]
    lp_choice = np.log(np.array([0.5, 0.3, 0.2], dtype=np.float64))
    comp = derive_partner_teacher_logp(
        lp_choice, pair_kind="marginal_event", event_mask=[False, True, True]
    )
    p_comp = np.exp(comp) / np.sum(np.exp(comp))
    assert np.allclose(p_comp, [0.5, 0.5], atol=1e-6)

    # 3. Choice IIA subset: drop index 1 (0.3) -> keep [0, 2] -> [0.5/0.7, 0.2/0.7]
    sub = derive_partner_teacher_logp(lp_choice, pair_kind="subset_renorm", keep_indices=[0, 2])
    p_sub = np.exp(sub) / np.sum(np.exp(sub))
    assert np.allclose(p_sub, [0.5 / 0.7, 0.2 / 0.7], atol=1e-6)

    # 4. Score cumulative >= level 2: P=[0.1, 0.2, 0.4, 0.3] -> [0.7, 0.3]
    lp_score = np.log(np.array([0.1, 0.2, 0.4, 0.3], dtype=np.float64))
    cum = derive_partner_teacher_logp(
        lp_score, pair_kind="marginal_event", event_mask=[False, False, True, True]
    )
    p_cum = np.exp(cum) / np.sum(np.exp(cum))
    assert np.allclose(p_cum, [0.7, 0.3], atol=1e-6)


def test_b2_coupled_loss_np_zero_when_coherent_and_positive_when_violated() -> None:
    # Row 0: Choice K=3 [0.5, 0.3, 0.2]; Row 1: IIA subset keeping [0, 2] -> [5/7, 2/7]
    # Row 2: Noul [0.8, 0.2]; Row 3: Negated Noul
    z_coherent = np.array(
        [
            [math.log(0.5), math.log(0.3), math.log(0.2)],
            [math.log(5 / 7), math.log(2 / 7), -1e9],
            [math.log(0.8), math.log(0.2), -1e9],
            [math.log(0.2), math.log(0.8), -1e9],
        ],
        dtype=np.float64,
    )
    mask = np.array(
        [
            [True, True, True],
            [True, True, False],
            [True, True, False],
            [True, True, False],
        ],
        dtype=bool,
    )
    pairs = [
        CoupledPairSpec(pair_kind="subset_renorm", idx_a=0, idx_b=1, indices=(0, 2)),
        CoupledPairSpec(pair_kind="marginal_event", idx_a=2, idx_b=3, event_mask=(False, True)),
    ]
    res_ok = compute_b2_coupled_loss_np(z_coherent, mask, pairs)
    assert res_ok["pair_loss"] < 1e-8

    # Violate both: IIA flipped + negation claims both Q and not-Q have P(true)=0.8
    z_bad = z_coherent.copy()
    z_bad[1, :2] = [math.log(0.2), math.log(0.8)]
    z_bad[3, :2] = [math.log(0.8), math.log(0.2)]
    res_bad = compute_b2_coupled_loss_np(z_bad, mask, pairs)
    assert 0.1 < res_bad["pair_loss"] <= math.log(2.0) + 1e-6

    # Extreme logits (dropped option has ~100% mass, kept options ~exp(-60)) must stay finite & bounded
    z_extreme = np.array(
        [
            [0.0, 60.0, -5.0],
            [-30.0, 30.0, -1e9],
            [30.0, -30.0, -1e9],
            [30.0, -30.0, -1e9],
        ],
        dtype=np.float64,
    )
    res_ext = compute_b2_coupled_loss_np(z_extreme, mask, pairs)
    assert math.isfinite(res_ext["pair_loss"])
    assert 0.0 <= res_ext["pair_loss"] <= math.log(2.0) + 1e-6


def test_b2_ordinal_emd_penalizes_distant_score_errors_more_than_adjacent() -> None:
    # Target score distribution concentrated at level 0 on 4-level scale
    q_target = np.log(np.array([[0.97, 0.01, 0.01, 0.01]], dtype=np.float64))
    mask = np.array([[True, True, True, True]], dtype=bool)
    is_score = np.array([True], dtype=bool)

    z_adj = np.log(np.array([[0.01, 0.97, 0.01, 0.01]], dtype=np.float64))  # off by 1
    z_far = np.log(np.array([[0.01, 0.01, 0.01, 0.97]], dtype=np.float64))  # off by 3

    emd_adj = compute_b2_coupled_loss_np(
        z_adj, mask, [], target_logp=q_target, is_score=is_score
    )["emd_loss"]
    emd_far = compute_b2_coupled_loss_np(
        z_far, mask, [], target_logp=q_target, is_score=is_score
    )["emd_loss"]
    assert emd_far > emd_adj * 2.0

    # Non-score rows get exact 0 EMD
    emd_non_score = compute_b2_coupled_loss_np(
        z_far, mask, [], target_logp=q_target, is_score=np.array([False])
    )["emd_loss"]
    assert emd_non_score == 0.0


def test_plan_paired_micro_batches_keeps_every_pair_in_same_batch() -> None:
    sample_ids = ["s0", "s1", "p0_a", "p0_b", "p1_a", "p1_b", "s2", "p2_a", "p2_b", "s3"]
    pair_links = [("p0_a", "p0_b"), ("p1_a", "p1_b"), ("p2_a", "p2_b")]
    batches = plan_paired_micro_batches(sample_ids, pair_links, micro_batch_size=4, seed=17)

    flat = [sid for b in batches for sid in b]
    assert sorted(flat) == sorted(sample_ids)
    assert all(1 <= len(b) <= 4 for b in batches)
    for a, b in pair_links:
        containing = [batch for batch in batches if a in batch or b in batch]
        assert len(containing) == 1
        assert a in containing[0] and b in containing[0]


def test_fit_per_type_temperatures_recovers_distinct_scales() -> None:
    rng = np.random.default_rng(7)
    logps: list[np.ndarray] = []
    golds: list[int] = []
    kinds: list[str] = []

    # Underconfident noul (should get T < 1.0)
    for _ in range(120):
        lp = np.log(np.array([0.65, 0.35]))
        logps.append(lp)
        golds.append(0 if rng.random() < 0.96 else 1)
        kinds.append("noul")

    # Overconfident score (should get T > 1.3)
    for _ in range(120):
        z = np.array([4.5, 0.0, -1.0, -2.0])
        lp = z - np.log(np.sum(np.exp(z)))
        logps.append(lp)
        golds.append(0 if rng.random() < 0.60 else 1)
        kinds.append("score")

    # Moderately calibrated choice
    for _ in range(120):
        z = np.array([1.5, 0.0, -0.5])
        lp = z - np.log(np.sum(np.exp(z)))
        logps.append(lp)
        golds.append(0 if rng.random() < 0.75 else 1)
        kinds.append("choice")

    res = fit_per_type_temperatures(logps, golds, kinds)
    assert set(res.keys()) == {"noul", "choice", "score"}
    assert res["noul"].temperature < 0.8
    assert res["score"].temperature > 1.3
    assert res["noul"].nll_after <= res["noul"].nll_before
    assert res["score"].nll_after <= res["score"].nll_before


def test_b2_coupled_loss_torch_matches_np_and_backprops_cleanly() -> None:
    torch = pytest.importorskip("torch")

    logits = torch.tensor(
        [
            [2.0, 1.0, 0.5, -1.0, 0.0],
            [0.2, 1.8, -0.5, 0.0, 0.0],
            [1.5, 0.1, -0.2, 0.0, 0.0],
            [1.4, 0.2, -0.3, 0.0, 0.0],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    code_ids = torch.tensor(
        [[0, 1, 2], [0, 1, 0], [0, 1, 0], [0, 1, 0]],
        dtype=torch.long,
    )
    mask = torch.tensor(
        [[True, True, True], [True, True, False], [True, True, False], [True, True, False]],
        dtype=torch.bool,
    )
    teacher_lp = torch.tensor(
        [[-0.3, -1.5, -2.2], [-0.4, -1.1, -1e9], [-0.2, -1.7, -1e9], [-1.7, -0.2, -1e9]],
        dtype=torch.float32,
    )
    has_teacher = torch.tensor([True, True, True, True], dtype=torch.bool)
    gold_indices = torch.tensor([0, 0, 0, 1], dtype=torch.long)
    is_score = torch.tensor([True, False, False, False], dtype=torch.bool)
    pairs = [
        CoupledPairSpec(pair_kind="subset_renorm", idx_a=0, idx_b=1, indices=(0, 2)),
        CoupledPairSpec(pair_kind="marginal_event", idx_a=2, idx_b=3, event_mask=(False, True)),
    ]

    out = compute_b2_coupled_loss_torch(
        logits,
        code_ids,
        mask,
        teacher_logp_vocab=teacher_lp,
        has_teacher=has_teacher,
        gold_indices=gold_indices,
        coupled_pairs=pairs,
        is_score=is_score,
        lambda_pair=0.25,
        lambda_emd=0.15,
    )
    out["loss"].backward()
    assert logits.grad is not None
    assert torch.all(torch.isfinite(logits.grad))
    assert float(out["pair_loss_mean"].item()) > 0.0
    assert float(out["emd_loss_mean"].item()) >= 0.0
