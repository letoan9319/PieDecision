"""Post-hoc temperature scaling (Guo et al. 2017) and risk-coverage defer policies (Section 8.4)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from piedecision.scoring import logsumexp, softmax_from_logp


@dataclass(frozen=True)
class CalibrationResult:
    """Fitted temperature scaling parameter and NLL before/after on cal_fit."""

    temperature: float
    nll_before: float
    nll_after: float
    num_samples: int


@dataclass(frozen=True)
class ThresholdPolicy:
    """Single-threshold auto-accept / defer policy with Wilson upper error bound."""

    observe_only: bool
    threshold: float | None
    coverage: float
    accepted_count: int
    empirical_error_rate: float | None
    upper_error_bound_95: float | None


@dataclass(frozen=True)
class NoulPolicy:
    """Two-threshold Noul defer policy: accept False <= t_low, accept True >= t_high, defer middle."""

    observe_only: bool
    t_low: float | None
    t_high: float | None
    coverage: float
    accepted_count: int
    empirical_error_rate: float | None
    upper_error_bound_95: float | None


def _mean_nll_at_temperature(
    logp_arrays: Sequence[np.ndarray],
    gold_indices: Sequence[int],
    temperature: float,
) -> float:
    total = 0.0
    for arr, g_idx in zip(logp_arrays, gold_indices, strict=True):
        scaled = arr / temperature
        total += float(-(scaled[g_idx] - float(logsumexp(scaled))))
    return total / len(logp_arrays)


def fit_temperature(
    logp_list: Sequence[np.ndarray | Sequence[float]],
    gold_indices: Sequence[int],
    *,
    t_min: float = 0.05,
    t_max: float = 10.0,
    max_iter: int = 80,
) -> CalibrationResult:
    """Fit a single positive scalar T_cal minimizing NLL of softmax(z / T_cal) on cal_fit."""
    if not logp_list or len(logp_list) != len(gold_indices):
        raise ValueError("logp_list and gold_indices must be non-empty and same length")
    if t_min <= 0.0 or t_max <= t_min:
        raise ValueError(f"Invalid temperature search bounds [{t_min}, {t_max}]")

    arrays = [np.asarray(x, dtype=np.float64) for x in logp_list]
    golds = [int(g) for g in gold_indices]
    nll_before = _mean_nll_at_temperature(arrays, golds, 1.0)

    # NLL is unimodal in log(T); golden-section search finds the global minimum accurately.
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    a = math.log(t_min)
    b = math.log(t_max)
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc = _mean_nll_at_temperature(arrays, golds, math.exp(c))
    fd = _mean_nll_at_temperature(arrays, golds, math.exp(d))

    for _ in range(max_iter):
        if abs(b - a) < 1e-7:
            break
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = _mean_nll_at_temperature(arrays, golds, math.exp(c))
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = _mean_nll_at_temperature(arrays, golds, math.exp(d))

    best_t = math.exp(0.5 * (a + b))
    nll_after = _mean_nll_at_temperature(arrays, golds, best_t)
    if nll_before <= nll_after:
        best_t = 1.0
        nll_after = nll_before

    return CalibrationResult(
        temperature=float(best_t),
        nll_before=float(nll_before),
        nll_after=float(nll_after),
        num_samples=len(arrays),
    )


def apply_temperature(
    logp_vocab: np.ndarray | Sequence[float],
    temperature: float,
) -> np.ndarray:
    """Apply fitted calibration temperature T_cal to raw vocab logprobs or logits."""
    return softmax_from_logp(logp_vocab, temperature=temperature)


def fit_per_type_temperatures(
    logp_list: Sequence[np.ndarray | Sequence[float]],
    gold_indices: Sequence[int],
    question_types: Sequence[str],
    *,
    t_min: float = 0.05,
    t_max: float = 10.0,
    max_iter: int = 80,
) -> dict[str, CalibrationResult]:
    """Fit separate post-hoc temperature scalars (T_noul, T_choice, T_score) per question type."""
    if not (len(logp_list) == len(gold_indices) == len(question_types)) or not logp_list:
        raise ValueError("logp_list, gold_indices, and question_types must be non-empty same length")

    buckets: dict[str, tuple[list[np.ndarray | Sequence[float]], list[int]]] = {}
    for lp, g, q_type in zip(logp_list, gold_indices, question_types, strict=True):
        key = str(q_type)
        if key not in buckets:
            buckets[key] = ([], [])
        buckets[key][0].append(lp)
        buckets[key][1].append(int(g))

    return {
        q_type: fit_temperature(lps, gs, t_min=t_min, t_max=t_max, max_iter=max_iter)
        for q_type, (lps, gs) in sorted(buckets.items())
    }


def wilson_upper_bound(errors: int, total: int, z: float = 1.959963984540054) -> float:
    """Upper bound of the 95% Wilson score interval for binomial error rate."""
    if total <= 0:
        return 1.0
    p_hat = errors / total
    denom = 1.0 + (z * z) / total
    center = p_hat + (z * z) / (2.0 * total)
    half = z * math.sqrt((p_hat * (1.0 - p_hat) + (z * z) / (4.0 * total)) / total)
    return float(min(1.0, (center + half) / denom))


def select_choice_defer_threshold(
    probs_list: Sequence[np.ndarray],
    gold_indices: Sequence[int],
    *,
    max_error_rate: float = 0.05,
    min_accepted: int = 20,
) -> ThresholdPolicy:
    """Select the lowest p_max threshold maximizing coverage while meeting the 95% upper error bound."""
    if not probs_list or len(probs_list) != len(gold_indices):
        raise ValueError("probs_list and gold_indices must be non-empty and match length")

    n = len(probs_list)
    p_maxes = np.array([float(np.max(p)) for p in probs_list], dtype=np.float64)
    is_err = np.array(
        [1 if int(np.argmax(p)) != int(g) else 0 for p, g in zip(probs_list, gold_indices, strict=True)],
        dtype=np.int64,
    )

    candidates = sorted(set(p_maxes.tolist()))
    best: ThresholdPolicy | None = None
    for thr in candidates:
        accepted_mask = p_maxes >= thr
        acc_n = int(np.sum(accepted_mask))
        if acc_n < min_accepted:
            continue
        errs = int(np.sum(is_err[accepted_mask]))
        emp_err = errs / acc_n
        ub = wilson_upper_bound(errs, acc_n)
        if ub <= max_error_rate:
            cov = acc_n / n
            if best is None or cov > best.coverage:
                best = ThresholdPolicy(
                    observe_only=False,
                    threshold=float(thr),
                    coverage=cov,
                    accepted_count=acc_n,
                    empirical_error_rate=emp_err,
                    upper_error_bound_95=ub,
                )

    if best is None:
        return ThresholdPolicy(
            observe_only=True,
            threshold=None,
            coverage=0.0,
            accepted_count=0,
            empirical_error_rate=None,
            upper_error_bound_95=None,
        )
    return best


def select_noul_defer_thresholds(
    p_true_list: Sequence[float],
    gold_bools: Sequence[bool],
    *,
    max_error_rate: float = 0.05,
    min_accepted: int = 20,
) -> NoulPolicy:
    """Select symmetric-margin or asymmetric (t_low, t_high) Noul defer thresholds on policy split."""
    if not p_true_list or len(p_true_list) != len(gold_bools):
        raise ValueError("p_true_list and gold_bools must be non-empty and match length")

    n = len(p_true_list)
    p_arr = np.asarray(p_true_list, dtype=np.float64)
    y_arr = np.asarray([bool(y) for y in gold_bools], dtype=bool)
    grid = np.linspace(0.05, 0.45, 41)

    best: NoulPolicy | None = None
    for margin in grid:
        t_low = float(margin)
        t_high = float(1.0 - margin)
        acc_false = p_arr <= t_low
        acc_true = p_arr >= t_high
        acc_mask = acc_false | acc_true
        acc_n = int(np.sum(acc_mask))
        if acc_n < min_accepted:
            continue
        errs = int(np.sum(acc_false & y_arr) + np.sum(acc_true & (~y_arr)))
        emp_err = errs / acc_n
        ub = wilson_upper_bound(errs, acc_n)
        if ub <= max_error_rate:
            cov = acc_n / n
            if best is None or cov > best.coverage:
                best = NoulPolicy(
                    observe_only=False,
                    t_low=t_low,
                    t_high=t_high,
                    coverage=cov,
                    accepted_count=acc_n,
                    empirical_error_rate=emp_err,
                    upper_error_bound_95=ub,
                )

    if best is None:
        return NoulPolicy(
            observe_only=True,
            t_low=None,
            t_high=None,
            coverage=0.0,
            accepted_count=0,
            empirical_error_rate=None,
            upper_error_bound_95=None,
        )
    return best


def select_score_defer_threshold(
    probs_list: Sequence[np.ndarray],
    gold_indices: Sequence[int],
    *,
    max_far_error_rate: float = 0.05,
    min_accepted: int = 20,
) -> ThresholdPolicy:
    """Select score p_max defer threshold controlling far errors (|argmax - gold| > 1)."""
    if not probs_list or len(probs_list) != len(gold_indices):
        raise ValueError("probs_list and gold_indices must be non-empty and match length")

    n = len(probs_list)
    p_maxes = np.array([float(np.max(p)) for p in probs_list], dtype=np.float64)
    is_far_err = np.array(
        [
            1 if abs(int(np.argmax(p)) - int(g)) > 1 else 0
            for p, g in zip(probs_list, gold_indices, strict=True)
        ],
        dtype=np.int64,
    )

    candidates = sorted(set(p_maxes.tolist()))
    best: ThresholdPolicy | None = None
    for thr in candidates:
        accepted_mask = p_maxes >= thr
        acc_n = int(np.sum(accepted_mask))
        if acc_n < min_accepted:
            continue
        errs = int(np.sum(is_far_err[accepted_mask]))
        emp_err = errs / acc_n
        ub = wilson_upper_bound(errs, acc_n)
        if ub <= max_far_error_rate:
            cov = acc_n / n
            if best is None or cov > best.coverage:
                best = ThresholdPolicy(
                    observe_only=False,
                    threshold=float(thr),
                    coverage=cov,
                    accepted_count=acc_n,
                    empirical_error_rate=emp_err,
                    upper_error_bound_95=ub,
                )

    if best is None:
        return ThresholdPolicy(
            observe_only=True,
            threshold=None,
            coverage=0.0,
            accepted_count=0,
            empirical_error_rate=None,
            upper_error_bound_95=None,
        )
    return best
