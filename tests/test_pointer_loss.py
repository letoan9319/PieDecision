"""TDD tests for p2-b2+ pointer loss (KL + Gold CE + Brier + Log-Space JSD + Ordinal EMD)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from piedecision.distill import CoupledPairSpec
from piedecision.pointer_loss import (
    PointerDistillBatchItem,
    build_pointer_padded_arrays,
    compute_pointer_b2_loss_np,
    compute_pointer_b2_loss_torch,
)

EXPECTED_KEYS = {
    "loss",
    "core_mean",
    "kd_mean",
    "ce_mean",
    "brier_mean",
    "pair_loss_mean",
    "emd_loss_mean",
}


def test_build_pointer_padded_arrays_shapes_dtypes_and_validation() -> None:
    items = [
        PointerDistillBatchItem(
            sample_id="s0",
            k=4,
            teacher_logp_vocab=[-0.5, -1.2, -2.0, -3.0],
            gold_index=0,
            is_score=True,
        ),
        PointerDistillBatchItem(
            sample_id="s1",
            k=2,
            teacher_logp_vocab=None,
            gold_index=1,
            is_score=False,
        ),
        PointerDistillBatchItem(
            sample_id="s2",
            k=3,
            teacher_logp_vocab=[-1.0, -1.1, -1.2],
            gold_index=None,
            is_score=True,
        ),
    ]
    batch = build_pointer_padded_arrays(items)

    assert batch["teacher_logp_vocab"].shape == (3, 4)
    assert batch["teacher_logp_vocab"].dtype == np.float32
    assert np.all(batch["teacher_logp_vocab"][1] == np.float32(-1e9))
    assert batch["teacher_logp_vocab"][2, 3] == np.float32(-1e9)

    assert batch["mask"].shape == (3, 4)
    assert batch["mask"].dtype == bool
    assert batch["mask"].sum(axis=1).tolist() == [4, 2, 3]

    assert batch["has_teacher"].tolist() == [True, False, True]
    assert batch["has_teacher"].dtype == bool

    assert batch["gold_indices"].tolist() == [0, 1, -1]
    assert batch["gold_indices"].dtype == np.int64

    assert batch["is_score"].tolist() == [True, False, True]
    assert batch["is_score"].dtype == bool

    with pytest.raises(ValueError, match="empty"):
        build_pointer_padded_arrays([])

    with pytest.raises(ValueError, match="teacher_logp"):
        build_pointer_padded_arrays(
            [PointerDistillBatchItem("bad_t", k=2, teacher_logp_vocab=[-0.5], gold_index=0)]
        )

    with pytest.raises(ValueError, match="gold_index"):
        build_pointer_padded_arrays(
            [PointerDistillBatchItem("bad_g", k=2, teacher_logp_vocab=None, gold_index=2)]
        )


def test_pointer_b2_loss_torch_matches_numpy_fp64_reference() -> None:
    torch = pytest.importorskip("torch")

    # 6-row variable-K batch (K in {2, 3, 4}) covering both, gold-only, teacher-only,
    # is_score=True, and all 4 CoupledPairSpec kinds.
    items = [
        PointerDistillBatchItem(
            sample_id="r0_base_score",
            k=4,
            teacher_logp_vocab=[math.log(0.1), math.log(0.2), math.log(0.5), math.log(0.2)],
            gold_index=2,
            is_score=True,
        ),
        PointerDistillBatchItem(
            sample_id="r1_marginal_teacher_only",
            k=2,
            teacher_logp_vocab=[math.log(0.7), math.log(0.3)],
            gold_index=None,
            is_score=False,
        ),
        PointerDistillBatchItem(
            sample_id="r2_subset_both",
            k=3,
            teacher_logp_vocab=[math.log(0.125), math.log(0.625), math.log(0.25)],
            gold_index=1,
            is_score=False,
        ),
        PointerDistillBatchItem(
            sample_id="r3_perm_score_teacher_only",
            k=4,
            teacher_logp_vocab=[math.log(0.1), math.log(0.2), math.log(0.5), math.log(0.2)],
            gold_index=None,
            is_score=True,
        ),
        PointerDistillBatchItem(
            sample_id="r4_merge_gold_only",
            k=2,
            teacher_logp_vocab=None,
            gold_index=1,
            is_score=False,
        ),
        PointerDistillBatchItem(
            sample_id="r5_score_gold_only",
            k=3,
            teacher_logp_vocab=None,
            gold_index=1,
            is_score=True,
        ),
    ]
    arrs = build_pointer_padded_arrays(items)

    logits_np = np.array(
        [
            [-0.4, 0.2, 1.5, 0.1],
            [0.9, -0.3, 99.0, -99.0],
            [-1.1, 1.3, 0.3, 42.0],
            [0.0, 0.5, 1.1, -0.2],
            [-0.6, 0.8, 12.0, -12.0],
            [0.2, 1.4, -0.5, 77.0],
        ],
        dtype=np.float32,
    )
    pairs = [
        CoupledPairSpec(
            pair_kind="marginal_event",
            idx_a=0,
            idx_b=1,
            event_mask=(False, False, True, True),
        ),
        CoupledPairSpec(
            pair_kind="subset_renorm",
            idx_a=0,
            idx_b=2,
            indices=(0, 2, 3),
        ),
        CoupledPairSpec(
            pair_kind="permutation_equivariant",
            idx_a=0,
            idx_b=3,
        ),
        CoupledPairSpec(
            pair_kind="partition_merge",
            idx_a=0,
            idx_b=4,
            merge_groups=((0, 1), (2, 3)),
        ),
    ]

    ref = compute_pointer_b2_loss_np(
        logits_np.astype(np.float64),
        arrs["mask"],
        teacher_logp_vocab=arrs["teacher_logp_vocab"],
        has_teacher=arrs["has_teacher"],
        gold_indices=arrs["gold_indices"],
        coupled_pairs=pairs,
        is_score=arrs["is_score"],
    )
    assert set(ref.keys()) == EXPECTED_KEYS
    for key, val in ref.items():
        assert math.isfinite(val), f"Non-finite reference {key}: {val}"

    logits_t = torch.tensor(logits_np, dtype=torch.float32, requires_grad=True)
    out = compute_pointer_b2_loss_torch(
        logits_t,
        torch.tensor(arrs["mask"], dtype=torch.bool),
        teacher_logp_vocab=torch.tensor(arrs["teacher_logp_vocab"], dtype=torch.float32),
        has_teacher=torch.tensor(arrs["has_teacher"], dtype=torch.bool),
        gold_indices=torch.tensor(arrs["gold_indices"], dtype=torch.long),
        coupled_pairs=pairs,
        is_score=torch.tensor(arrs["is_score"], dtype=torch.bool),
    )
    assert set(out.keys()) == EXPECTED_KEYS
    assert out["loss"].requires_grad is True
    for key in EXPECTED_KEYS - {"loss"}:
        assert out[key].requires_grad is False, f"{key} must be detached"

    for key in EXPECTED_KEYS:
        diff = abs(float(out[key].item()) - ref[key])
        assert diff < 1e-5, f"Mismatch on {key}: torch={float(out[key].item())} vs np={ref[key]}"


def test_pointer_brier_loss_improves_calibration_and_respects_mask() -> None:
    torch = pytest.importorskip("torch")

    # Target q = [0.7, 0.3] on K=2 (padded to max_K=4)
    q_probs = [0.7, 0.3]
    teacher_lp = np.array(
        [[math.log(q_probs[0]), math.log(q_probs[1]), -1e9, -1e9]],
        dtype=np.float32,
    )
    mask = np.array([[True, True, False, False]], dtype=bool)
    has_teacher = np.array([True], dtype=bool)

    # Exact calibration: p == q -> Brier == 0.0
    logits_exact = torch.tensor(
        [[math.log(q_probs[0]), math.log(q_probs[1]), 50.0, -50.0]],
        dtype=torch.float32,
    )
    out_exact = compute_pointer_b2_loss_torch(
        logits_exact,
        torch.tensor(mask),
        teacher_logp_vocab=torch.tensor(teacher_lp),
        has_teacher=torch.tensor(has_teacher),
    )
    assert float(out_exact["brier_mean"].item()) < 1e-7

    # Overconfident prediction: p = [0.99, 0.01] -> strictly higher Brier
    logits_overconf = torch.tensor(
        [[math.log(0.99), math.log(0.01), -99.0, 99.0]],
        dtype=torch.float32,
    )
    out_overconf = compute_pointer_b2_loss_torch(
        logits_overconf,
        torch.tensor(mask),
        teacher_logp_vocab=torch.tensor(teacher_lp),
        has_teacher=torch.tensor(has_teacher),
    )
    assert float(out_overconf["brier_mean"].item()) > 0.15

    # Perturbing masked logits & masked teacher_logp must not change Brier or total loss
    logits_exact_masked_pert = torch.tensor(
        [[math.log(q_probs[0]), math.log(q_probs[1]), -123.0, 456.0]],
        dtype=torch.float32,
    )
    teacher_lp_pert = np.array(
        [[math.log(q_probs[0]), math.log(q_probs[1]), 100.0, 200.0]],
        dtype=np.float32,
    )
    out_pert = compute_pointer_b2_loss_torch(
        logits_exact_masked_pert,
        torch.tensor(mask),
        teacher_logp_vocab=torch.tensor(teacher_lp_pert),
        has_teacher=torch.tensor(has_teacher),
    )
    assert abs(float(out_pert["brier_mean"].item()) - float(out_exact["brier_mean"].item())) < 1e-7
    assert abs(float(out_pert["loss"].item()) - float(out_exact["loss"].item())) < 1e-7

    # Unsupervised batch (no teacher, no gold) yields exact 0.0 Brier
    out_unsup = compute_pointer_b2_loss_torch(
        logits_overconf,
        torch.tensor(mask),
        teacher_logp_vocab=None,
        has_teacher=torch.tensor([False]),
        gold_indices=torch.tensor([-1]),
    )
    assert float(out_unsup["brier_mean"].item()) == 0.0


def test_pointer_b2_loss_mixed_k_extreme_logits_finite_grads() -> None:
    torch = pytest.importorskip("torch")

    max_k = 32
    bsz = 4
    mask_np = np.zeros((bsz, max_k), dtype=bool)
    mask_np[0, :2] = True
    mask_np[1, :32] = True
    mask_np[2, :2] = True
    mask_np[3, :32] = True

    rng = np.random.default_rng(123)
    logits_np = rng.uniform(-80.0, 80.0, size=(bsz, max_k)).astype(np.float32)
    # Force explicit extremes on active and masked slots
    logits_np[0, :2] = [-80.0, 80.0]
    logits_np[0, 2:] = 80.0
    logits_np[1, 0] = 80.0
    logits_np[1, 1:32] = -80.0
    logits_np[2, :2] = [80.0, -80.0]
    logits_np[2, 2:] = -80.0

    teacher_np = np.full((bsz, max_k), -1e9, dtype=np.float32)
    teacher_np[0, :2] = [-80.0, 0.0]
    teacher_np[1, :32] = np.linspace(-80.0, 0.0, 32, dtype=np.float32)
    # Row 2 is gold-only, Row 3 is neither teacher nor gold
    has_teacher_np = np.array([True, True, False, False], dtype=bool)
    gold_np = np.array([-1, 31, 0, -1], dtype=np.int64)
    is_score_np = np.array([False, True, False, True], dtype=bool)

    pairs = [
        CoupledPairSpec(
            pair_kind="marginal_event",
            idx_a=1,
            idx_b=2,
            event_mask=tuple([True] * 16 + [False] * 16),
        ),
        CoupledPairSpec(
            pair_kind="permutation_equivariant",
            idx_a=1,
            idx_b=3,
        ),
    ]

    logits_t = torch.tensor(logits_np, dtype=torch.float32, requires_grad=True)
    mask_t = torch.tensor(mask_np, dtype=torch.bool)
    out = compute_pointer_b2_loss_torch(
        logits_t,
        mask_t,
        teacher_logp_vocab=torch.tensor(teacher_np, dtype=torch.float32),
        has_teacher=torch.tensor(has_teacher_np, dtype=torch.bool),
        gold_indices=torch.tensor(gold_np, dtype=torch.long),
        coupled_pairs=pairs,
        is_score=torch.tensor(is_score_np, dtype=torch.bool),
    )

    assert torch.isfinite(out["loss"])
    for key in EXPECTED_KEYS:
        assert torch.isfinite(out[key]), f"Non-finite {key}"

    out["loss"].backward()
    assert logits_t.grad is not None
    assert torch.all(torch.isfinite(logits_t.grad))
    assert torch.all(logits_t.grad[~mask_t] == 0.0)


def test_pointer_b2_loss_emd_sensitivity_bf16_and_zero_lambdas() -> None:
    torch = pytest.importorskip("torch")

    mask_np = np.array([[True, True, True, True]], dtype=bool)
    gold_np = np.array([0], dtype=np.int64)
    is_score_np = np.array([True], dtype=bool)

    logits_adj = np.array([[0.0, 6.0, 0.0, 0.0]], dtype=np.float32)  # predicts level 1
    logits_far = np.array([[0.0, 0.0, 0.0, 6.0]], dtype=np.float32)  # predicts level 3

    emd_adj = compute_pointer_b2_loss_np(
        logits_adj, mask_np, gold_indices=gold_np, is_score=is_score_np
    )["emd_loss_mean"]
    emd_far = compute_pointer_b2_loss_np(
        logits_far, mask_np, gold_indices=gold_np, is_score=is_score_np
    )["emd_loss_mean"]
    assert emd_far > emd_adj * 2.0

    # Non-score row yields exact 0.0 EMD
    emd_non_score = compute_pointer_b2_loss_np(
        logits_far, mask_np, gold_indices=gold_np, is_score=np.array([False])
    )["emd_loss_mean"]
    assert emd_non_score == 0.0

    # bfloat16 logits still compute in FP32 and match FP64 reference closely
    logits_bf16 = torch.tensor(logits_far, dtype=torch.bfloat16, requires_grad=True)
    out_bf16 = compute_pointer_b2_loss_torch(
        logits_bf16,
        torch.tensor(mask_np),
        gold_indices=torch.tensor(gold_np),
        is_score=torch.tensor(is_score_np),
        lambda_brier=0.0,
        lambda_pair=0.0,
        lambda_emd=0.0,
    )
    ref_zero_lam = compute_pointer_b2_loss_np(
        logits_far.astype(np.float64),
        mask_np,
        gold_indices=gold_np,
        is_score=is_score_np,
        lambda_brier=0.0,
        lambda_pair=0.0,
        lambda_emd=0.0,
    )
    for key in EXPECTED_KEYS:
        assert abs(float(out_bf16[key].item()) - ref_zero_lam[key]) < 1e-2
    assert abs(float(out_bf16["loss"].item()) - float(out_bf16["core_mean"].item())) < 1e-6
    out_bf16["loss"].backward()
    assert logits_bf16.grad is not None
    assert torch.all(torch.isfinite(logits_bf16.grad))


def test_pointer_loss_gold_gated_teacher_soft_targets_and_new_pair_kinds() -> None:
    torch = pytest.importorskip("torch")

    # Row 0: choice K=3 where teacher is WRONG (argmax=0, gold=2) -> gated out when gate_wrong_teacher=True
    # Row 1: choice K=4 irrelevant_option partner of Row 0 (original options at indices (0, 2, 3), irrelevant at 1)
    # Row 2: score K=4 gold-only (gold=1) -> ordinal neighbor smoothing puts mass on {0, 1, 2}, NOT 3
    # Row 3: noul K=2 weaker proposition (p_true should be >= Row 4)
    # Row 4: noul K=2 stronger proposition (monotonic_geq partner of Row 3)
    items = [
        PointerDistillBatchItem(
            sample_id="c_wrong_teacher",
            k=3,
            teacher_logp_vocab=[math.log(0.85), math.log(0.10), math.log(0.05)],
            gold_index=2,
            is_score=False,
        ),
        PointerDistillBatchItem(
            sample_id="c_irrel_partner",
            k=4,
            teacher_logp_vocab=None,
            gold_index=3,
            is_score=False,
        ),
        PointerDistillBatchItem(
            sample_id="sc_gold_only",
            k=4,
            teacher_logp_vocab=None,
            gold_index=1,
            is_score=True,
        ),
        PointerDistillBatchItem(
            sample_id="n_weak",
            k=2,
            teacher_logp_vocab=None,
            gold_index=0,
            is_score=False,
        ),
        PointerDistillBatchItem(
            sample_id="n_strong",
            k=2,
            teacher_logp_vocab=None,
            gold_index=1,
            is_score=False,
        ),
    ]
    arrs = build_pointer_padded_arrays(items)
    # Student predicts Row 0 right (option 2), Row 3 weak p_true < Row 4 strong p_true (violates monotonic_geq)
    logits_np = np.array(
        [
            [-2.0, -1.0, 2.5, 0.0],
            [-1.5, -3.0, -0.5, 2.0],
            [-1.0, 2.0, -0.2, -3.0],
            [-0.5, 0.5, 0.0, 0.0],  # p_true ~ 0.27
            [1.0, -1.0, 0.0, 0.0],  # p_true ~ 0.73 > 0.27 -> violates monotonic_geq
        ],
        dtype=np.float32,
    )
    pairs = [
        CoupledPairSpec(
            pair_kind="irrelevant_option",
            idx_a=0,
            idx_b=1,
            indices=(0, 2, 3),
        ),
        CoupledPairSpec(
            pair_kind="monotonic_geq",
            idx_a=3,
            idx_b=4,
        ),
    ]

    ref = compute_pointer_b2_loss_np(
        logits_np.astype(np.float64),
        arrs["mask"],
        teacher_logp_vocab=arrs["teacher_logp_vocab"],
        has_teacher=arrs["has_teacher"],
        gold_indices=arrs["gold_indices"],
        coupled_pairs=pairs,
        is_score=arrs["is_score"],
        gate_wrong_teacher=True,
        gold_label_smoothing=0.04,
    )
    logits_t = torch.tensor(logits_np, dtype=torch.float32, requires_grad=True)
    out = compute_pointer_b2_loss_torch(
        logits_t,
        torch.tensor(arrs["mask"], dtype=torch.bool),
        teacher_logp_vocab=torch.tensor(arrs["teacher_logp_vocab"], dtype=torch.float32),
        has_teacher=torch.tensor(arrs["has_teacher"], dtype=torch.bool),
        gold_indices=torch.tensor(arrs["gold_indices"], dtype=torch.long),
        coupled_pairs=pairs,
        is_score=torch.tensor(arrs["is_score"], dtype=torch.bool),
        gate_wrong_teacher=True,
        gold_label_smoothing=0.04,
    )
    for key in EXPECTED_KEYS:
        assert abs(float(out[key].item()) - ref[key]) < 1e-5, f"Mismatch on {key}"

    # Wrong teacher on Row 0 was gated out -> kd_mean must be strictly 0.0
    assert float(out["kd_mean"].item()) == 0.0
    # Pair loss must be positive (both irrelevant_option and violated monotonic_geq contribute)
    assert float(out["pair_loss_mean"].item()) > 0.05

    # When monotonic_geq is satisfied (p_weak >= p_strong), monotonic penalty is strictly 0.0
    logits_mono_ok = logits_np.copy()
    logits_mono_ok[3, :2] = [2.0, -2.0]  # p_weak ~ 0.98
    logits_mono_ok[4, :2] = [-2.0, 2.0]  # p_strong ~ 0.02
    mono_ok = compute_pointer_b2_loss_np(
        logits_mono_ok.astype(np.float64),
        arrs["mask"],
        gold_indices=arrs["gold_indices"],
        coupled_pairs=[CoupledPairSpec(pair_kind="monotonic_geq", idx_a=3, idx_b=4)],
        is_score=arrs["is_score"],
    )
    assert mono_ok["pair_loss_mean"] == 0.0

    # Ordinal neighbor smoothing on score row: exact smoothed target [0.04, 0.92, 0.04, 0.0] yields Brier == 0.0
    score_target = np.array([0.04, 0.92, 0.04, 1e-12], dtype=np.float64)
    score_logits = np.log(score_target)[None, :]
    sc_brier = compute_pointer_b2_loss_np(
        score_logits,
        np.array([[True, True, True, True]], dtype=bool),
        gold_indices=np.array([1], dtype=np.int64),
        is_score=np.array([True], dtype=bool),
        gold_label_smoothing=0.04,
    )["brier_mean"]
    assert sc_brier < 1e-7

    out["loss"].backward()
    assert logits_t.grad is not None and torch.all(torch.isfinite(logits_t.grad))
    assert torch.all(logits_t.grad[~torch.tensor(arrs["mask"], dtype=torch.bool)] == 0.0)


def test_pointer_b2_loss_tpu_static_batch_padding_exact_parity_and_zero_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")

    items = [
        PointerDistillBatchItem(
            sample_id="r0",
            k=4,
            teacher_logp_vocab=[math.log(0.1), math.log(0.2), math.log(0.5), math.log(0.2)],
            gold_index=2,
            is_score=True,
        ),
        PointerDistillBatchItem(
            sample_id="r1",
            k=2,
            teacher_logp_vocab=[math.log(0.7), math.log(0.3)],
            gold_index=0,
            is_score=False,
        ),
        PointerDistillBatchItem(
            sample_id="r2",
            k=3,
            teacher_logp_vocab=None,
            gold_index=1,
            is_score=True,
        ),
    ]
    pairs = [
        CoupledPairSpec(pair_kind="marginal_event", idx_a=0, idx_b=1, event_mask=(False, False, True, True)),
    ]

    unpadded = build_pointer_padded_arrays(items)
    padded = build_pointer_padded_arrays(items, max_k=8, pad_to_batch_size=8)
    assert padded["mask"].shape == (8, 8)
    assert padded["row_mask"].tolist() == [True, True, True, False, False, False, False, False]

    logits_small = np.array(
        [
            [-0.4, 0.2, 1.5, 0.1],
            [0.9, -0.3, 0.0, 0.0],
            [0.2, 1.4, -0.5, 0.0],
        ],
        dtype=np.float32,
    )
    logits_big = np.full((8, 8), -1e9, dtype=np.float32)
    logits_big[:3, :4] = logits_small

    z_small = torch.tensor(logits_small, dtype=torch.float32, requires_grad=True)
    out_small = compute_pointer_b2_loss_torch(
        z_small,
        torch.tensor(unpadded["mask"], dtype=torch.bool),
        teacher_logp_vocab=torch.tensor(unpadded["teacher_logp_vocab"], dtype=torch.float32),
        has_teacher=torch.tensor(unpadded["has_teacher"], dtype=torch.bool),
        gold_indices=torch.tensor(unpadded["gold_indices"], dtype=torch.long),
        coupled_pairs=pairs,
        is_score=torch.tensor(unpadded["is_score"], dtype=torch.bool),
        gold_label_smoothing=0.04,
    )
    out_small["loss"].backward()

    # Assert ZERO `.item()` host-device syncs inside compute_pointer_b2_loss_torch!
    def _forbid_item(self: object) -> None:
        raise AssertionError("Host-device .item() sync forbidden inside TPU loss!")

    z_big = torch.tensor(logits_big, dtype=torch.float32, requires_grad=True)
    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "item", _forbid_item)
        out_big = compute_pointer_b2_loss_torch(
            z_big,
            torch.tensor(padded["mask"], dtype=torch.bool),
            teacher_logp_vocab=torch.tensor(padded["teacher_logp_vocab"], dtype=torch.float32),
            has_teacher=torch.tensor(padded["has_teacher"], dtype=torch.bool),
            gold_indices=torch.tensor(padded["gold_indices"], dtype=torch.long),
            coupled_pairs=pairs,
            is_score=torch.tensor(padded["is_score"], dtype=torch.bool),
            gold_label_smoothing=0.04,
            row_mask=torch.tensor(padded["row_mask"], dtype=torch.bool),
        )
    out_big["loss"].backward()

    for key in EXPECTED_KEYS:
        assert abs(float(out_big[key].item()) - float(out_small[key].item())) < 1e-6, f"Mismatch on {key}"

    assert z_small.grad is not None and z_big.grad is not None
    assert torch.allclose(z_big.grad[:3, :4], z_small.grad, atol=1e-6)
    assert torch.all(z_big.grad[3:] == 0.0)
    assert torch.all(z_big.grad[:, 4:] == 0.0)


def test_pointer_b2_loss_smooth_tv_and_probe_only_unsupervised_core_mask() -> None:
    torch = pytest.importorskip("torch")

    # Row 0: base score with gold; Row 1: probe_only Noul (no gold, no teacher) coupled via marginal_event
    items = [
        PointerDistillBatchItem(
            sample_id="base_score",
            k=4,
            teacher_logp_vocab=None,
            gold_index=2,
            is_score=True,
        ),
        PointerDistillBatchItem(
            sample_id="probe_cum",
            k=2,
            teacher_logp_vocab=None,
            gold_index=None,
            is_score=False,
        ),
    ]
    arrs = build_pointer_padded_arrays(items)
    # Score puts ~0.70 mass on levels {2, 3}, while probe predicts only ~0.27 -> large TV gap!
    logits_np = np.array(
        [
            [-1.0, -0.5, 0.8, 0.2],
            [-0.5, 0.5, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    pairs = [
        CoupledPairSpec(pair_kind="marginal_event", idx_a=0, idx_b=1, event_mask=(False, False, True, True)),
    ]

    ref = compute_pointer_b2_loss_np(
        logits_np.astype(np.float64),
        arrs["mask"],
        gold_indices=arrs["gold_indices"],
        coupled_pairs=pairs,
        is_score=arrs["is_score"],
        lambda_pair=1.0,
        lambda_pair_tv=0.5,
        mask_unsupervised_core=True,
    )
    z_t = torch.tensor(logits_np, dtype=torch.float32, requires_grad=True)
    out = compute_pointer_b2_loss_torch(
        z_t,
        torch.tensor(arrs["mask"], dtype=torch.bool),
        gold_indices=torch.tensor(arrs["gold_indices"], dtype=torch.long),
        coupled_pairs=pairs,
        is_score=torch.tensor(arrs["is_score"], dtype=torch.bool),
        lambda_pair=1.0,
        lambda_pair_tv=0.5,
        mask_unsupervised_core=True,
    )
    for key in EXPECTED_KEYS:
        assert abs(float(out[key].item()) - ref[key]) < 1e-5, f"Mismatch on {key}"

    # With mask_unsupervised_core=True, core_mean equals the supervised Row 0 CE (not diluted by 2x!)
    out_unmasked = compute_pointer_b2_loss_torch(
        z_t.detach(),
        torch.tensor(arrs["mask"], dtype=torch.bool),
        gold_indices=torch.tensor(arrs["gold_indices"], dtype=torch.long),
        coupled_pairs=pairs,
        is_score=torch.tensor(arrs["is_score"], dtype=torch.bool),
        lambda_pair=1.0,
        lambda_pair_tv=0.0,
        mask_unsupervised_core=False,
    )
    assert abs(float(out["core_mean"].item()) - 2.0 * float(out_unmasked["core_mean"].item())) < 1e-5
    # Adding lambda_pair_tv=0.5 strictly increases total loss when there is a TV gap
    assert float(out["loss"].item()) > float(out["core_mean"].item()) + float(out["pair_loss_mean"].item()) + 0.10

    out["loss"].backward()
    assert z_t.grad is not None and torch.all(torch.isfinite(z_t.grad))
    # Probe row 1 receives strong non-zero gradient purely from marginal consistency (zero binary CE!)
    assert float(z_t.grad[1, :2].abs().sum().item()) > 0.05


def test_pointer_loss_detach_unsupervised_pair_anchor_protects_supervised_base() -> None:
    torch = pytest.importorskip("torch")

    items = [
        PointerDistillBatchItem(
            sample_id="base_score",
            k=4,
            teacher_logp_vocab=None,
            gold_index=2,
            is_score=True,
        ),
        PointerDistillBatchItem(
            sample_id="probe_cum",
            k=2,
            teacher_logp_vocab=None,
            gold_index=None,
            is_score=False,
        ),
    ]
    arrs = build_pointer_padded_arrays(items)
    logits_np = np.array(
        [
            [-1.0, -0.5, 0.8, 0.2],
            [-0.5, 0.5, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    pairs = [
        CoupledPairSpec(pair_kind="marginal_event", idx_a=0, idx_b=1, event_mask=(False, False, True, True)),
    ]

    # Run with pure pair loss (core/brier/emd = 0) by passing only pair weights on detached anchor
    z_det = torch.tensor(logits_np, dtype=torch.float32, requires_grad=True)
    out_det = compute_pointer_b2_loss_torch(
        z_det,
        torch.tensor(arrs["mask"], dtype=torch.bool),
        gold_indices=torch.tensor(arrs["gold_indices"], dtype=torch.long),
        coupled_pairs=pairs,
        is_score=torch.tensor(arrs["is_score"], dtype=torch.bool),
        lambda_brier=0.0,
        lambda_pair=1.0,
        lambda_pair_tv=0.5,
        lambda_emd=0.0,
        mask_unsupervised_core=True,
        detach_unsupervised_pair_anchor=True,
    )
    # Subtract core_mean so only pair_loss + pair_tv gradients flow
    pair_only_loss = out_det["loss"] - out_det["core_mean"]
    # Wait: core_mean in output is detached, so compare grad against a no-pair run!
    z_nopair = torch.tensor(logits_np, dtype=torch.float32, requires_grad=True)
    out_nopair = compute_pointer_b2_loss_torch(
        z_nopair,
        torch.tensor(arrs["mask"], dtype=torch.bool),
        gold_indices=torch.tensor(arrs["gold_indices"], dtype=torch.long),
        coupled_pairs=(),
        is_score=torch.tensor(arrs["is_score"], dtype=torch.bool),
        lambda_brier=0.0,
        lambda_pair=0.0,
        lambda_pair_tv=0.0,
        lambda_emd=0.0,
        mask_unsupervised_core=True,
        detach_unsupervised_pair_anchor=True,
    )
    _ = pair_only_loss
    out_det["loss"].backward()
    out_nopair["loss"].backward()

    assert z_det.grad is not None and z_nopair.grad is not None
    # Supervised base row 0 gradient is 100% IDENTICAL to no-pair run (zero corruption from probe_only!)
    assert torch.allclose(z_det.grad[0], z_nopair.grad[0], atol=1e-6)
    # Unsupervised probe row 1 still receives full consistency gradient toward base row 0!
    assert float(z_det.grad[1, :2].abs().sum().item()) > 0.05




