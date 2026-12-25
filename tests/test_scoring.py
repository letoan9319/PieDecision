"""Tests for probability extraction, PriDe debiasing, and B1 masked KD/CE math."""

from __future__ import annotations

import math

import numpy as np
import pytest

from piedecision.schema import ErrorCode, PieDecisionError, ScoreLevel
from piedecision.scoring import (
    aggregate_permutation_passes,
    build_choice_answer,
    build_noul_answer,
    build_score_answer,
    compute_b1_distillation_loss_np,
    cross_check_scoring_paths,
    debias_logp_with_prior,
    depermute_logprobs,
    estimate_code_priors,
    extract_vocab_logprobs,
    softmax_from_logp,
    total_variation_distance,
    valid_mass_from_logp,
)


def test_plan_section_5_hand_worked_example() -> None:
    """Verify exact Section 5.1 hand example: A=0.024, B=0.720, C=0.056 -> [0.90, 0.03, 0.07]."""
    # Remaining probability mass 0.200 sits on a non-option token (index 3)
    vocab_probs = np.array([0.024, 0.720, 0.056, 0.200], dtype=np.float64)
    logits = np.log(vocab_probs)  # shift-invariant raw logits

    # codes_by_option for canonical [pay, ship, other] is [B, A, C] -> token IDs [1, 0, 2]
    ell_canonical, valid_mass = extract_vocab_logprobs(logits, code_token_ids=[1, 0, 2])
    assert math.isclose(valid_mass, 0.800, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(valid_mass_from_logp(ell_canonical), 0.800, rel_tol=1e-6, abs_tol=1e-6)

    q_t1 = softmax_from_logp(ell_canonical, temperature=1.0)
    np.testing.assert_allclose(q_t1, [0.90, 0.03, 0.07], atol=1e-6)

    # Low valid_mass (0.008) with identical ratio yields identical conditional probs
    low_mass_probs = np.array([0.00024, 0.00720, 0.00056, 0.992], dtype=np.float64)
    ell_low, valid_mass_low = extract_vocab_logprobs(np.log(low_mass_probs), [1, 0, 2])
    assert math.isclose(valid_mass_low, 0.008, rel_tol=1e-5, abs_tol=1e-5)
    np.testing.assert_allclose(softmax_from_logp(ell_low, 1.0), [0.90, 0.03, 0.07], atol=1e-6)

    # Higher temperature softens distribution
    q_t2 = softmax_from_logp(ell_canonical, temperature=2.0)
    assert q_t2[0] < q_t1[0]
    assert q_t2[1] > q_t1[1]
    assert math.isclose(float(q_t2.sum()), 1.0, abs_tol=1e-6)


def test_depermute_logprobs_reorders_and_rejects_missing_codes() -> None:
    raw = {"A": -3.72970145, "B": -0.32850407, "C": -2.88240359}
    canonical = depermute_logprobs(raw, codes_by_option=["B", "A", "C"])
    np.testing.assert_allclose(canonical, [-0.32850407, -3.72970145, -2.88240359], atol=1e-6)

    with pytest.raises(PieDecisionError) as exc_info:
        depermute_logprobs({"A": -0.5, "B": -1.2}, codes_by_option=["A", "B", "C"])
    assert exc_info.value.code == ErrorCode.INFERENCE_ERROR


def test_aggregate_permutation_passes_averages_probabilities_not_logprobs() -> None:
    # Two permutations with sharply different confidence
    p0 = np.array([0.90, 0.10], dtype=np.float64)
    p1 = np.array([0.50, 0.50], dtype=np.float64)
    ell0 = np.log(p0)
    ell1 = np.log(p1)

    agg = aggregate_permutation_passes([ell0, ell1], temperature=1.0)
    np.testing.assert_allclose(agg, [0.70, 0.30], atol=1e-6)

    # Explicitly differs from softmax(mean(logp))
    wrong_geom = softmax_from_logp(0.5 * (ell0 + ell1), temperature=1.0)
    assert abs(agg[0] - wrong_geom[0]) > 0.04


def test_total_variation_distance_and_pride_debiasing() -> None:
    p = np.array([0.8, 0.2])
    q = np.array([0.5, 0.5])
    assert math.isclose(total_variation_distance(p, q), 0.3, abs_tol=1e-7)

    # Synthetic model with strong bias toward code A (+log(4) bias on A vs B)
    # True underlying content probabilities are [0.5, 0.5]
    # Pass 0: option0=A, option1=B -> probs by code: A=0.8, B=0.2
    # Pass 1: option0=B, option1=A -> probs by code: A=0.8, B=0.2
    log_prior = estimate_code_priors(
        [{"A": 0.8, "B": 0.2}, {"A": 0.8, "B": 0.2}],
        codes=["A", "B"],
    )
    assert log_prior["A"] > log_prior["B"]

    biased_logp_canonical = np.log(np.array([0.8, 0.2]))
    debiased = debias_logp_with_prior(biased_logp_canonical, ["A", "B"], log_prior)
    debiased_probs = softmax_from_logp(debiased, temperature=1.0)
    np.testing.assert_allclose(debiased_probs, [0.5, 0.5], atol=1e-6)


def test_build_typed_answers_matches_plan_examples() -> None:
    choice_ans = build_choice_answer(["pay", "ship", "other"], np.array([0.90, 0.03, 0.07]))
    assert choice_ans.choice == "pay"
    assert math.isclose(choice_ans.p_max, 0.90, abs_tol=1e-6)

    noul_ans = build_noul_answer(np.array([0.04, 0.96]))
    assert math.isclose(noul_ans.p_true, 0.04, abs_tol=1e-6)

    levels = [
        ScoreLevel(value=0, description="L0"),
        ScoreLevel(value=1, description="L1"),
        ScoreLevel(value=2, description="L2"),
        ScoreLevel(value=3, description="L3"),
        ScoreLevel(value=4, description="L4"),
    ]
    score_ans = build_score_answer(levels, np.array([0.01, 0.04, 0.85, 0.08, 0.02]))
    assert math.isclose(score_ans.expected, 2.06, abs_tol=1e-6)
    assert set(score_ans.probabilities.keys()) == {"0", "1", "2", "3", "4"}


def test_b1_masked_variable_k_loss_zero_kl_when_identical_and_no_nan() -> None:
    # Batch of 2 samples: sample 0 has K=2 (padded to 4), sample 1 has K=4
    teacher_logp = np.array(
        [
            [-0.2, -1.8, -999.0, -999.0],
            [-0.5, -1.2, -2.3, -3.1],
        ],
        dtype=np.float32,
    )
    mask = np.array(
        [
            [True, True, False, False],
            [True, True, True, True],
        ],
        dtype=bool,
    )
    # Identical student logits -> KD must be ~0 for T=1, 2, 4
    for temp in (1.0, 2.0, 4.0):
        out = compute_b1_distillation_loss_np(
            student_option_logits=teacher_logp.copy(),
            teacher_logp_vocab=teacher_logp,
            mask=mask,
            gold_indices=np.array([0, 1]),
            valid_mass=np.array([0.95, 0.90], dtype=np.float32),
            temperature=temp,
            alpha_ce=0.5,
            valid_mass_weight=0.05,
        )
        assert np.all(np.isfinite(out["total"]))
        assert np.all(out["kd"] < 1e-5)
        assert np.all(out["ce"] > 0.0)
        assert np.all(out["valid_mass_reg"] > 0.0)

    # Unlabeled sample (gold_index == -1) uses pure KD (CE == 0)
    out_unlabeled = compute_b1_distillation_loss_np(
        student_option_logits=np.array([[0.0, 0.0, 0.0, 0.0], [0.1, 0.2, 0.3, 0.4]], dtype=np.float32),
        teacher_logp_vocab=teacher_logp,
        mask=mask,
        gold_indices=np.array([-1, 0]),
        valid_mass=None,
        temperature=2.0,
        alpha_ce=0.5,
        valid_mass_weight=0.0,
    )
    assert out_unlabeled["ce"][0] == 0.0
    assert out_unlabeled["total"][0] == pytest.approx(out_unlabeled["kd"][0], abs=1e-6)
    assert np.all(np.isfinite(out_unlabeled["total"]))


def test_cross_check_scoring_paths_detects_drift_and_rank_flips() -> None:
    ref = [np.array([0.80, 0.20]), np.array([0.55, 0.45])]
    fast_ok = [np.array([0.804, 0.196]), np.array([0.548, 0.452])]
    report_ok = cross_check_scoring_paths(ref, fast_ok)
    assert report_ok.passed is True
    assert report_ok.max_abs_prob_diff < 0.01
    assert report_ok.rank_flips_above_margin == 0

    fast_bad = [np.array([0.75, 0.25]), np.array([0.48, 0.52])]
    report_bad = cross_check_scoring_paths(ref, fast_bad)
    assert report_bad.passed is False
    assert report_bad.max_abs_prob_diff >= 0.05
    assert report_bad.rank_flips_above_margin == 1
