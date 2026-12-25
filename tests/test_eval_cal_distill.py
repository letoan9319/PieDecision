"""Tests for evaluation metrics, temperature calibration, defer policies, and distill helpers."""

from __future__ import annotations

import math

import numpy as np
import pytest

from piedecision.calibrate import (
    apply_temperature,
    fit_temperature,
    select_choice_defer_threshold,
    select_noul_defer_thresholds,
    select_score_defer_threshold,
)
from piedecision.distill import (
    DistillBatchItem,
    build_padded_batch_arrays,
    resolve_lora_target_modules,
)
from piedecision.evaluate import (
    PredictionRecord,
    brier_binary,
    brier_multiclass,
    check_student_gate,
    check_teacher_gate,
    compute_six_cell_nll,
    expected_calibration_error,
    paired_group_bootstrap_ci,
)


def _make_six_cell_records(correct_prob: float = 0.85) -> list[PredictionRecord]:
    recs: list[PredictionRecord] = []
    other_2 = 1.0 - correct_prob
    other_5 = (1.0 - correct_prob) / 4.0
    for lang in ("vi", "en"):
        for idx in range(4):
            gid = f"g-{lang}-{idx}"
            recs.append(
                PredictionRecord(
                    sample_id=f"c-{lang}-{idx}",
                    group_id=gid,
                    schema_family=f"fam_c_{idx % 2}",
                    kind="choice",
                    state_lang=lang,
                    option_ids=["a", "b"],
                    probs=np.array([correct_prob, other_2]),
                    gold_id="a",
                )
            )
            recs.append(
                PredictionRecord(
                    sample_id=f"n-{lang}-{idx}",
                    group_id=gid,
                    schema_family="fam_n_0",
                    kind="noul",
                    state_lang=lang,
                    option_ids=["true", "false"],
                    probs=np.array([correct_prob, other_2]),
                    gold_id="true",
                )
            )
            recs.append(
                PredictionRecord(
                    sample_id=f"s-{lang}-{idx}",
                    group_id=gid,
                    schema_family="fam_s_0",
                    kind="score",
                    state_lang=lang,
                    option_ids=["0", "1", "2", "3", "4"],
                    probs=np.array([other_5, other_5, correct_prob, other_5, other_5]),
                    gold_id="2",
                    level_values=[0.0, 1.0, 2.0, 3.0, 4.0],
                )
            )
    return recs


def test_brier_conventions_and_conditional_ece() -> None:
    # Binary Brier is (p - y)^2; multiclass Brier is sum_k (p_k - y_k)^2
    assert math.isclose(brier_binary(0.8, 1), 0.04, abs_tol=1e-9)
    assert math.isclose(brier_multiclass(np.array([0.8, 0.2]), 0), 0.08, abs_tol=1e-9)

    # ECE skipped cleanly when N < min_samples (100)
    small = expected_calibration_error(np.linspace(0.5, 0.9, 20), np.ones(20))
    assert small["ece"] is None
    assert small["skipped_reason"] is not None

    # ECE computed on N >= 100
    rng = np.random.default_rng(17)
    confs = rng.uniform(0.5, 1.0, size=200)
    correct = (rng.uniform(0.0, 1.0, size=200) < confs).astype(float)
    large = expected_calibration_error(confs, correct, num_bins=10, min_samples=100)
    assert large["ece"] is not None
    assert 0.0 <= large["ece"] <= 1.0
    assert sum(large["bin_counts"]) == 200


def test_six_cell_nll_and_paired_group_bootstrap_and_gates() -> None:
    strong = _make_six_cell_records(correct_prob=0.88)
    weak = _make_six_cell_records(correct_prob=0.60)

    eval_strong = compute_six_cell_nll(strong)
    eval_weak = compute_six_cell_nll(weak)

    assert eval_strong.six_cell_nll < eval_weak.six_cell_nll
    assert math.isclose(eval_strong.six_cell_nll, -math.log(0.88), abs_tol=1e-5)
    assert eval_strong.choice_accuracy == 1.0
    assert eval_strong.valid_coverage == 1.0

    # Paired bootstrap shows weak minus strong is strictly > 0
    ci = paired_group_bootstrap_ci(
        strong,
        weak,
        metric_fn=lambda rs: compute_six_cell_nll(rs).six_cell_nll,
        n_resamples=300,
        seed=17,
    )
    assert ci.point_diff > 0.2
    assert ci.ci_low > 0.0
    assert ci.num_groups == 8

    # Weak challenger fails teacher gate against strong primary
    assert check_teacher_gate(eval_strong, eval_weak, ci).accepted is False

    # Nearly identical challenger passes teacher gate
    close = _make_six_cell_records(correct_prob=0.875)
    eval_close = compute_six_cell_nll(close)
    ci_close = paired_group_bootstrap_ci(
        strong,
        close,
        metric_fn=lambda rs: compute_six_cell_nll(rs).six_cell_nll,
        n_resamples=300,
        seed=17,
    )
    assert check_teacher_gate(eval_strong, eval_close, ci_close).accepted is True

    # Student gate requires both quality tolerances AND >= 30% speed/cost reduction
    assert check_student_gate(eval_strong, eval_close, speed_or_cost_reduction=0.40).accepted is True
    assert check_student_gate(eval_strong, eval_close, speed_or_cost_reduction=0.10).accepted is False


def test_temperature_calibration_reduces_overconfident_nll() -> None:
    # Overconfident logits: true class wins 75% of the time, but logits imply >99% confidence
    rng = np.random.default_rng(42)
    logps = []
    golds = []
    for _ in range(200):
        is_correct = rng.random() < 0.75
        logits = np.array([5.0, 0.0, -1.0], dtype=np.float64)
        logps.append(logits - np.log(np.sum(np.exp(logits))))
        golds.append(0 if is_correct else 1)

    res = fit_temperature(logps, golds)
    assert res.temperature > 1.5
    assert res.nll_after < res.nll_before

    calibrated_probs = apply_temperature(logps[0], res.temperature)
    assert calibrated_probs[0] < 0.95
    assert math.isclose(float(calibrated_probs.sum()), 1.0, abs_tol=1e-6)


def test_policy_defer_thresholds_for_choice_noul_and_score() -> None:
    # Choice: high-confidence predictions are accurate; low-confidence ones are noisy
    choice_probs = [np.array([0.96, 0.04])] * 60 + [np.array([0.55, 0.45])] * 40
    choice_golds = [0] * 60 + [1] * 25 + [0] * 15
    policy = select_choice_defer_threshold(choice_probs, choice_golds, max_error_rate=0.08, min_accepted=20)
    assert policy.observe_only is False
    assert policy.threshold is not None and policy.threshold >= 0.90
    assert policy.coverage == pytest.approx(0.60, abs=0.05)

    # Noul: two-sided thresholds defer middle uncertain region
    noul_p = [0.95] * 40 + [0.50] * 20 + [0.05] * 40
    noul_y = [True] * 40 + [True, False] * 10 + [False] * 40
    noul_pol = select_noul_defer_thresholds(noul_p, noul_y, max_error_rate=0.08, min_accepted=20)
    assert noul_pol.observe_only is False
    assert noul_pol.t_low is not None and noul_pol.t_high is not None
    assert noul_pol.t_low < noul_pol.t_high
    assert noul_pol.coverage >= 0.75

    # Score: far-error (> 1 level) threshold
    score_probs = (
        [np.array([0.01, 0.04, 0.90, 0.04, 0.01])] * 60
        + [np.array([0.35, 0.20, 0.15, 0.15, 0.15])] * 40
    )
    score_golds = [2] * 60 + [4] * 40
    score_pol = select_score_defer_threshold(score_probs, score_golds, max_far_error_rate=0.08, min_accepted=20)
    assert score_pol.observe_only is False
    assert score_pol.coverage == pytest.approx(0.60, abs=0.05)


def test_lora_target_resolver_excludes_vision_and_captures_deltanet_and_mlp() -> None:
    fake_modules = [
        "model.visual.blocks.0.attn.q_proj",
        "model.visual.blocks.0.mlp.gate_proj",
        "model.language_model.layers.0.linear_attn.in_proj_qkv",
        "model.language_model.layers.0.linear_attn.in_proj_z",
        "model.language_model.layers.0.linear_attn.in_proj_ba",
        "model.language_model.layers.0.linear_attn.out_proj",
        "model.language_model.layers.0.mlp.gate_proj",
        "model.language_model.layers.0.mlp.up_proj",
        "model.language_model.layers.0.mlp.down_proj",
        "model.language_model.layers.3.self_attn.q_proj",
        "model.language_model.layers.3.self_attn.k_proj",
        "model.language_model.layers.3.self_attn.v_proj",
        "model.language_model.layers.3.self_attn.o_proj",
    ]
    plan = resolve_lora_target_modules(fake_modules, include_mlp=True)
    assert plan.counts_by_group["excluded_vision"] == 2
    assert plan.counts_by_group["gated_deltanet"] == 4
    assert plan.counts_by_group["attention"] == 4
    assert plan.counts_by_group["mlp"] == 3
    assert all("visual" not in m for m in plan.matched_module_paths)

    plan_no_mlp = resolve_lora_target_modules(fake_modules, include_mlp=False)
    assert plan_no_mlp.counts_by_group["mlp"] == 0


def test_build_padded_batch_arrays_handles_mixed_k_and_unlabeled_items() -> None:
    items = [
        DistillBatchItem(
            sample_id="s1",
            code_token_ids=[32, 33],
            teacher_logp_vocab=[-0.2, -1.7],
            gold_index=0,
        ),
        DistillBatchItem(
            sample_id="s2",
            code_token_ids=[32, 33, 34, 35],
            teacher_logp_vocab=[-0.4, -1.5, -2.1, -3.0],
            gold_index=None,
        ),
    ]
    batch = build_padded_batch_arrays(items)
    assert batch["code_token_ids"].shape == (2, 4)
    assert batch["mask"].tolist() == [
        [True, True, False, False],
        [True, True, True, True],
    ]
    assert batch["gold_indices"].tolist() == [0, -1]
