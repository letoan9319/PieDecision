"""FP32/FP64 probability extraction, PriDe debiasing, cross-checking, and B1 loss reference math."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from piedecision.schema import (
    ChoiceAnswer,
    ErrorCode,
    NoulAnswer,
    PieDecisionError,
    ScoreAnswer,
    ScoreLevel,
    format_level_key,
)


@dataclass(frozen=True)
class CrossCheckReport:
    """Comparison summary between reference forward pass and fast batch engine (e.g. vLLM)."""

    num_samples: int
    max_abs_prob_diff: float
    median_abs_prob_diff: float
    top1_agreement: float
    rank_flips_above_margin: int
    passed: bool


def logsumexp(x: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    """Numerically stable log-sum-exp in float64."""
    arr = np.asarray(x, dtype=np.float64)
    max_val = np.max(arr, axis=axis, keepdims=True)
    shifted = arr - max_val
    summed = np.sum(np.exp(shifted), axis=axis, keepdims=True)
    out = max_val + np.log(summed)
    if not keepdims:
        out = np.squeeze(out, axis=axis)
    return out


def extract_vocab_logprobs(
    logits: np.ndarray,
    code_token_ids: Sequence[int],
) -> tuple[np.ndarray, float]:
    """Extract raw vocab log-probabilities for target code token IDs and T=1 valid_mass.

    Computes in float64 for numerical stability and returns float32 logp_vocab aligned to
    `code_token_ids`, matching Section 5.1:
        ell_i      = z[c_i] - logsumexp(z)
        valid_mass = exp(logsumexp(ell_1, ..., ell_K))
    """
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim != 1:
        raise PieDecisionError(
            ErrorCode.INFERENCE_ERROR,
            f"Expected 1D vocab logits, got shape {z.shape}",
        )
    if not np.all(np.isfinite(z)):
        raise PieDecisionError(
            ErrorCode.INFERENCE_ERROR,
            "Vocab logits contain non-finite values",
        )
    vocab_size = z.shape[0]
    ids = list(code_token_ids)
    for tok_id in ids:
        if tok_id < 0 or tok_id >= vocab_size:
            raise PieDecisionError(
                ErrorCode.INFERENCE_ERROR,
                f"Code token ID {tok_id} out of vocab bounds [0, {vocab_size})",
            )

    lse_full = float(logsumexp(z))
    ell = z[ids] - lse_full
    valid_mass = float(np.exp(logsumexp(ell)))
    return ell.astype(np.float32), valid_mass


def valid_mass_from_logp(logp_vocab: np.ndarray | Sequence[float]) -> float:
    """Compute T=1 total probability mass assigned to valid option codes from raw vocab logprobs."""
    arr = np.asarray(logp_vocab, dtype=np.float64)
    return float(np.exp(logsumexp(arr)))


def depermute_logprobs(
    logp_by_key: Mapping[str, float] | Mapping[int, float],
    codes_by_option: Sequence[str] | Sequence[int],
) -> np.ndarray:
    """Reorder raw logprobs from displayed code/token map into canonical option_id order.

    Never fills missing codes with 0 — raises INFERENCE_ERROR if any code is absent.
    """
    out: list[float] = []
    missing: list[str | int] = []
    for key in codes_by_option:
        if key not in logp_by_key:  # type: ignore[operator]
            missing.append(key)
        else:
            val = float(logp_by_key[key])  # type: ignore[index]
            if not math.isfinite(val):
                raise PieDecisionError(
                    ErrorCode.INFERENCE_ERROR,
                    f"Non-finite logprob for code {key!r}: {val}",
                )
            out.append(val)
    if missing:
        raise PieDecisionError(
            ErrorCode.INFERENCE_ERROR,
            f"Missing logprobs for required option codes: {missing}",
            {"missing": missing},
        )
    return np.asarray(out, dtype=np.float32)


def softmax_from_logp(
    logp_vocab: np.ndarray | Sequence[float],
    temperature: float = 1.0,
) -> np.ndarray:
    """Compute conditional probabilities q_i(T) = softmax(ell / T)[i] over the K valid codes."""
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    arr = np.asarray(logp_vocab, dtype=np.float64) / float(temperature)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def aggregate_permutation_passes(
    logp_passes: Sequence[np.ndarray | Sequence[float]],
    temperature: float = 1.0,
) -> np.ndarray:
    """Average probabilities across de-permuted passes: mean_r(softmax(ell_r / T))."""
    if not logp_passes:
        raise ValueError("logp_passes must not be empty")
    probs = [softmax_from_logp(ell, temperature=temperature) for ell in logp_passes]
    mean_probs = np.mean(np.stack(probs, axis=0), axis=0)
    return mean_probs / np.sum(mean_probs)


def total_variation_distance(
    p: np.ndarray | Sequence[float],
    q: np.ndarray | Sequence[float],
) -> float:
    """Compute TV(p, q) = 0.5 * sum(|p_i - q_i|)."""
    pa = np.asarray(p, dtype=np.float64)
    qa = np.asarray(q, dtype=np.float64)
    return float(0.5 * np.sum(np.abs(pa - qa)))


def estimate_code_priors(
    pass_probs_by_code: Sequence[Mapping[str, float]],
    codes: Sequence[str],
    eps: float = 1e-8,
) -> dict[str, float]:
    """Estimate PriDe log-prior bias per option letter across permuted scoring passes.

    Reference: Zheng et al. (ICLR Spotlight), "Large Language Models Are Not Robust
    Multiple Choice Selectors". Returns zero-centered log-priors per code.
    """
    if not pass_probs_by_code:
        raise ValueError("pass_probs_by_code must not be empty")
    totals = {code: 0.0 for code in codes}
    counts = {code: 0 for code in codes}
    for probs in pass_probs_by_code:
        for code in codes:
            if code in probs:
                totals[code] += max(float(probs[code]), eps)
                counts[code] += 1

    means = {}
    for code in codes:
        if counts[code] == 0:
            raise ValueError(f"Code {code!r} never observed in pass_probs_by_code")
        means[code] = totals[code] / counts[code]

    log_vals = np.array([math.log(means[c]) for c in codes], dtype=np.float64)
    log_vals = log_vals - float(np.mean(log_vals))
    return {code: float(lv) for code, lv in zip(codes, log_vals, strict=True)}


def debias_logp_with_prior(
    logp_canonical: np.ndarray | Sequence[float],
    codes_by_option: Sequence[str],
    log_prior_by_code: Mapping[str, float],
) -> np.ndarray:
    """Subtract PriDe estimated code log-prior from canonical option log-probabilities."""
    arr = np.asarray(logp_canonical, dtype=np.float64).copy()
    if len(arr) != len(codes_by_option):
        raise ValueError("logp_canonical and codes_by_option length mismatch")
    for idx, code in enumerate(codes_by_option):
        arr[idx] -= float(log_prior_by_code.get(code, 0.0))
    return arr.astype(np.float32)


def build_choice_answer(option_ids: Sequence[str], probs: np.ndarray | Sequence[float]) -> ChoiceAnswer:
    """Construct validated ChoiceAnswer from canonical option IDs and conditional probabilities."""
    p = np.asarray(probs, dtype=np.float64)
    p = p / np.sum(p)
    best_idx = int(np.argmax(p))
    prob_map = {opt_id: float(val) for opt_id, val in zip(option_ids, p, strict=True)}
    return ChoiceAnswer(
        type="choice",
        choice=str(option_ids[best_idx]),
        probabilities=prob_map,
        p_max=float(p[best_idx]),
    )


def build_noul_answer(probs: np.ndarray | Sequence[float]) -> NoulAnswer:
    """Construct validated NoulAnswer from canonical [p_true, p_false] probabilities."""
    p = np.asarray(probs, dtype=np.float64)
    if p.shape != (2,):
        raise ValueError(f"Noul probabilities must have length 2, got shape {p.shape}")
    p = p / np.sum(p)
    p_true = float(np.clip(p[0], 0.0, 1.0))
    return NoulAnswer(type="noul", p_true=p_true)


def build_score_answer(
    levels: Sequence[ScoreLevel],
    probs: np.ndarray | Sequence[float],
) -> ScoreAnswer:
    """Construct validated ScoreAnswer with level probabilities and expected value."""
    p = np.asarray(probs, dtype=np.float64)
    if len(p) != len(levels):
        raise ValueError(f"Score probs length ({len(p)}) != levels length ({len(levels)})")
    p = p / np.sum(p)
    prob_map = {
        format_level_key(lvl.value): float(val) for lvl, val in zip(levels, p, strict=True)
    }
    expected = float(sum(float(lvl.value) * float(val) for lvl, val in zip(levels, p, strict=True)))
    return ScoreAnswer(type="score", probabilities=prob_map, expected=expected)


def _masked_log_softmax_np(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Row-wise masked log-softmax in float64 without producing NaN on masked-out slots."""
    neg_large = -1e30
    safe_x = np.where(mask, x, neg_large)
    row_max = np.max(safe_x, axis=-1, keepdims=True)
    shifted = np.where(mask, safe_x - row_max, -1e30)
    exp_sum = np.sum(np.where(mask, np.exp(shifted), 0.0), axis=-1, keepdims=True)
    lse = row_max + np.log(np.maximum(exp_sum, 1e-300))
    return np.where(mask, x - lse, 0.0)


def compute_b1_distillation_loss_np(
    student_option_logits: np.ndarray,
    teacher_logp_vocab: np.ndarray,
    mask: np.ndarray,
    gold_indices: np.ndarray | None = None,
    valid_mass: np.ndarray | None = None,
    *,
    temperature: float = 2.0,
    alpha_ce: float = 0.5,
    valid_mass_weight: float = 0.05,
) -> dict[str, np.ndarray]:
    """Reference NumPy implementation of Decision B1 masked variable-K KD + CE + valid_mass loss.

    Args:
        student_option_logits: [B, max_K] raw student logits gathered at canonical code token IDs.
        teacher_logp_vocab: [B, max_K] teacher raw vocab log-probabilities aligned to canonical IDs.
        mask: [B, max_K] boolean mask indicating active options (True) vs padding (False).
        gold_indices: Optional [B] int indices into [0, K-1]; entries < 0 denote unlabeled samples.
        valid_mass: Optional [B] student valid_mass in (0, 1] at T=1 for auxiliary regularization.
        temperature: Forward-KL distillation temperature T > 0.
        alpha_ce: CE mixing weight in [0, 1] on gold-labeled samples.
        valid_mass_weight: Weight lambda for auxiliary -log(valid_mass) penalty.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if not (0.0 <= alpha_ce <= 1.0):
        raise ValueError(f"alpha_ce must be in [0, 1], got {alpha_ce}")
    if valid_mass_weight < 0.0:
        raise ValueError(f"valid_mass_weight must be >= 0, got {valid_mass_weight}")

    z = np.asarray(student_option_logits, dtype=np.float64)
    t_lp = np.asarray(teacher_logp_vocab, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    if z.shape != t_lp.shape or z.shape != m.shape or z.ndim != 2:
        raise ValueError("student_option_logits, teacher_logp_vocab, and mask must share [B, K]")
    if not np.all(np.any(m, axis=-1)):
        raise ValueError("Every sample in batch must have at least one unmasked option")

    bsz = z.shape[0]
    log_q = _masked_log_softmax_np(t_lp / temperature, m)
    q = np.where(m, np.exp(log_q), 0.0)
    log_p_t = _masked_log_softmax_np(z / temperature, m)

    # Exact masked KL(q || p_T) * T^2 avoiding 0 * -inf = NaN
    kl_terms = np.where(m, q * (log_q - log_p_t), 0.0)
    kd = np.sum(kl_terms, axis=-1) * (temperature * temperature)

    # CE at T=1 on samples with valid gold_index >= 0
    log_p_1 = _masked_log_softmax_np(z, m)
    ce = np.zeros(bsz, dtype=np.float64)
    has_gold = np.zeros(bsz, dtype=bool)
    if gold_indices is not None:
        g_idx = np.asarray(gold_indices, dtype=np.int64)
        if g_idx.shape != (bsz,):
            raise ValueError(f"gold_indices must have shape ({bsz},), got {g_idx.shape}")
        has_gold = g_idx >= 0
        for i in range(bsz):
            if has_gold[i]:
                gi = int(g_idx[i])
                if not m[i, gi]:
                    raise ValueError(f"Sample {i} gold_index {gi} points to a masked option")
                ce[i] = -log_p_1[i, gi]

    # Auxiliary valid_mass regularization: lambda * (-log(valid_mass))
    if valid_mass is not None and valid_mass_weight > 0.0:
        vm = np.clip(np.asarray(valid_mass, dtype=np.float64), 1e-12, 1.0)
        vm_reg = valid_mass_weight * (-np.log(vm))
    else:
        vm_reg = np.zeros(bsz, dtype=np.float64)

    core = np.where(has_gold, alpha_ce * ce + (1.0 - alpha_ce) * kd, kd)
    total = core + vm_reg
    return {
        "total": total.astype(np.float32),
        "kd": kd.astype(np.float32),
        "ce": ce.astype(np.float32),
        "valid_mass_reg": vm_reg.astype(np.float32),
    }


def cross_check_scoring_paths(
    ref_probs: Sequence[np.ndarray],
    fast_probs: Sequence[np.ndarray],
    *,
    max_prob_diff_threshold: float = 0.01,
    rank_flip_margin: float = 0.02,
) -> CrossCheckReport:
    """Cross-check reference forward pass vs fast batch engine across fixture samples (Section 5.2)."""
    if len(ref_probs) != len(fast_probs) or len(ref_probs) == 0:
        raise ValueError("ref_probs and fast_probs must be non-empty and have equal length")

    all_diffs: list[float] = []
    top1_matches = 0
    rank_flips_above_margin = 0

    for rp, fp in zip(ref_probs, fast_probs, strict=True):
        ra = np.asarray(rp, dtype=np.float64)
        fa = np.asarray(fp, dtype=np.float64)
        if ra.shape != fa.shape:
            raise ValueError(f"Shape mismatch in cross-check: {ra.shape} vs {fa.shape}")
        all_diffs.extend(np.abs(ra - fa).tolist())
        r_top = int(np.argmax(ra))
        f_top = int(np.argmax(fa))
        if r_top == f_top:
            top1_matches += 1
        else:
            sorted_r = np.sort(ra)
            margin = float(sorted_r[-1] - sorted_r[-2]) if len(sorted_r) >= 2 else 1.0
            if margin > rank_flip_margin:
                rank_flips_above_margin += 1

    max_diff = float(np.max(all_diffs))
    median_diff = float(np.median(all_diffs))
    n = len(ref_probs)
    passed = (max_diff <= max_prob_diff_threshold) and (rank_flips_above_margin == 0)

    return CrossCheckReport(
        num_samples=n,
        max_abs_prob_diff=max_diff,
        median_abs_prob_diff=median_diff,
        top1_agreement=top1_matches / n,
        rank_flips_above_margin=rank_flips_above_margin,
        passed=passed,
    )
