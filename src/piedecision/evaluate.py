"""Evaluation metrics, 6-cell schema-family NLL, paired group bootstrap CI, and selection gates."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from piedecision.scoring import logsumexp


@dataclass(frozen=True)
class PredictionRecord:
    """Single scored prediction for evaluation and paired bootstrap analysis."""

    sample_id: str
    group_id: str
    schema_family: str
    kind: str
    state_lang: str
    option_ids: list[str]
    probs: np.ndarray
    gold_id: str
    logp_canonical: np.ndarray | None = None
    level_values: list[float] | None = None
    valid_mass: float = 1.0
    is_error: bool = False


@dataclass(frozen=True)
class EvalSummary:
    """Aggregated evaluation summary following Section 8.1 conventions."""

    num_total: int
    num_valid: int
    valid_coverage: float
    six_cell_nll: float
    cell_nlls: dict[str, float]
    choice_accuracy: float | None
    choice_accuracy_by_lang: dict[str, float]
    noul_brier: float | None
    score_mae: float | None
    score_within_one: float | None
    mean_valid_mass: float
    ece_choice: dict[str, Any]


@dataclass(frozen=True)
class BootstrapCI:
    """Paired group-level bootstrap confidence interval for metric(B) - metric(A)."""

    point_diff: float
    ci_low: float
    ci_high: float
    num_groups: int
    n_resamples: int


@dataclass(frozen=True)
class GateDecision:
    """Accept/reject decision with human-readable rule check breakdown."""

    accepted: bool
    reasons: list[str] = field(default_factory=list)


def nll_for_record(rec: PredictionRecord, eps: float = 1e-12) -> float:
    """Compute exact natural-log NLL using log-space when raw logp_canonical is available."""
    gold_idx = rec.option_ids.index(rec.gold_id)
    if rec.logp_canonical is not None:
        arr = np.asarray(rec.logp_canonical, dtype=np.float64)
        log_probs = arr - float(logsumexp(arr))
        return float(-log_probs[gold_idx])
    p = float(np.clip(rec.probs[gold_idx], eps, 1.0))
    return float(-math.log(p))


def brier_binary(p_true: float, y_true: int | bool) -> float:
    """Binary Brier score: (p_true - y)^2."""
    return float((float(p_true) - float(int(y_true))) ** 2)


def brier_multiclass(probs: np.ndarray | Sequence[float], gold_idx: int) -> float:
    """Multi-class Brier score: sum_k (p_k - y_k)^2 (Section 8.1 convention)."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.zeros_like(p)
    y[gold_idx] = 1.0
    return float(np.sum((p - y) ** 2))


def expected_calibration_error(
    confidences: Sequence[float] | np.ndarray,
    corrects: Sequence[float] | np.ndarray,
    *,
    num_bins: int = 10,
    min_samples: int = 100,
) -> dict[str, Any]:
    """Compute equal-mass (quantile) ECE with reliability bin stats; skips cleanly if N < min_samples."""
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(corrects, dtype=np.float64)
    n = int(len(conf))
    if n < min_samples:
        return {
            "ece": None,
            "num_samples": n,
            "bin_counts": [],
            "bins": [],
            "skipped_reason": f"N={n} < min_samples={min_samples}",
        }
    order = np.argsort(conf)
    conf_sorted = conf[order]
    corr_sorted = corr[order]
    idx_bins = np.array_split(np.arange(n), num_bins)

    ece = 0.0
    bin_counts: list[int] = []
    bins_info: list[dict[str, float | int]] = []
    for idxs in idx_bins:
        if len(idxs) == 0:
            continue
        c_mean = float(np.mean(conf_sorted[idxs]))
        a_mean = float(np.mean(corr_sorted[idxs]))
        cnt = int(len(idxs))
        ece += (cnt / n) * abs(a_mean - c_mean)
        bin_counts.append(cnt)
        bins_info.append({"count": cnt, "mean_confidence": c_mean, "accuracy": a_mean})

    return {
        "ece": float(ece),
        "num_samples": n,
        "bin_counts": bin_counts,
        "bins": bins_info,
        "skipped_reason": None,
    }


def compute_six_cell_nll(
    records: Sequence[PredictionRecord],
    *,
    ece_num_bins: int = 10,
    ece_min_samples: int = 100,
) -> EvalSummary:
    """Compute Section 8.1 primary selection metric: 6-cell macro-averaged schema-family NLL."""
    num_total = len(records)
    if num_total == 0:
        raise ValueError("Cannot evaluate empty prediction list")

    valid_records = [r for r in records if not r.is_error]
    num_valid = len(valid_records)
    valid_coverage = num_valid / num_total

    cell_family_nlls: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    choice_correct_all: list[float] = []
    choice_conf_all: list[float] = []
    choice_by_lang: dict[str, list[float]] = defaultdict(list)
    noul_briers: list[float] = []
    score_maes: list[float] = []
    score_w1: list[float] = []
    valid_masses: list[float] = []

    for rec in valid_records:
        nll = nll_for_record(rec)
        cell_family_nlls[(rec.kind, rec.state_lang)][rec.schema_family].append(nll)
        valid_masses.append(float(rec.valid_mass))
        gold_idx = rec.option_ids.index(rec.gold_id)
        pred_idx = int(np.argmax(rec.probs))

        if rec.kind == "choice":
            is_corr = 1.0 if pred_idx == gold_idx else 0.0
            choice_correct_all.append(is_corr)
            choice_conf_all.append(float(np.max(rec.probs)))
            choice_by_lang[rec.state_lang].append(is_corr)
        elif rec.kind == "noul":
            true_idx = rec.option_ids.index("true")
            p_true = float(rec.probs[true_idx])
            noul_briers.append(brier_binary(p_true, 1 if rec.gold_id == "true" else 0))
        elif rec.kind == "score":
            values = rec.level_values or [float(x) for x in rec.option_ids]
            expected = float(np.sum(np.asarray(values, dtype=np.float64) * rec.probs))
            gold_val = float(values[gold_idx])
            score_maes.append(abs(expected - gold_val))
            score_w1.append(1.0 if abs(pred_idx - gold_idx) <= 1 else 0.0)

    cell_nlls: dict[str, float] = {}
    for (kind, lang), fam_map in sorted(cell_family_nlls.items()):
        fam_means = [float(np.mean(vals)) for vals in fam_map.values()]
        cell_nlls[f"{kind}:{lang}"] = float(np.mean(fam_means))

    six_cell = float(np.mean(list(cell_nlls.values()))) if cell_nlls else float("inf")
    choice_acc = float(np.mean(choice_correct_all)) if choice_correct_all else None
    choice_acc_lang = {k: float(np.mean(v)) for k, v in sorted(choice_by_lang.items())}
    noul_brier_val = float(np.mean(noul_briers)) if noul_briers else None
    score_mae_val = float(np.mean(score_maes)) if score_maes else None
    score_w1_val = float(np.mean(score_w1)) if score_w1 else None
    mean_vm = float(np.mean(valid_masses)) if valid_masses else 0.0
    ece_choice = expected_calibration_error(
        choice_conf_all,
        choice_correct_all,
        num_bins=ece_num_bins,
        min_samples=ece_min_samples,
    )

    return EvalSummary(
        num_total=num_total,
        num_valid=num_valid,
        valid_coverage=valid_coverage,
        six_cell_nll=six_cell,
        cell_nlls=cell_nlls,
        choice_accuracy=choice_acc,
        choice_accuracy_by_lang=choice_acc_lang,
        noul_brier=noul_brier_val,
        score_mae=score_mae_val,
        score_within_one=score_w1_val,
        mean_valid_mass=mean_vm,
        ece_choice=ece_choice,
    )


def paired_group_bootstrap_ci(
    records_a: Sequence[PredictionRecord],
    records_b: Sequence[PredictionRecord],
    *,
    metric_fn: Callable[[Sequence[PredictionRecord]], float],
    n_resamples: int = 2000,
    ci_level: float = 0.95,
    seed: int = 17,
) -> BootstrapCI:
    """Paired bootstrap CI for metric(B) - metric(A), resampling jointly by group_id."""
    groups_a: dict[str, list[PredictionRecord]] = defaultdict(list)
    groups_b: dict[str, list[PredictionRecord]] = defaultdict(list)
    for r in records_a:
        groups_a[r.group_id].append(r)
    for r in records_b:
        groups_b[r.group_id].append(r)

    shared_groups = sorted(set(groups_a) & set(groups_b))
    if not shared_groups:
        raise ValueError("No overlapping group_ids between records_a and records_b")

    flat_a = [r for g in shared_groups for r in groups_a[g]]
    flat_b = [r for g in shared_groups for r in groups_b[g]]
    point_diff = float(metric_fn(flat_b) - metric_fn(flat_a))

    rng = np.random.default_rng(seed)
    n_g = len(shared_groups)
    diffs = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        chosen = rng.integers(0, n_g, size=n_g)
        sample_a = [r for idx in chosen for r in groups_a[shared_groups[int(idx)]]]
        sample_b = [r for idx in chosen for r in groups_b[shared_groups[int(idx)]]]
        diffs[i] = float(metric_fn(sample_b) - metric_fn(sample_a))

    alpha = 1.0 - ci_level
    ci_low = float(np.quantile(diffs, alpha / 2.0))
    ci_high = float(np.quantile(diffs, 1.0 - alpha / 2.0))
    return BootstrapCI(
        point_diff=point_diff,
        ci_low=ci_low,
        ci_high=ci_high,
        num_groups=n_g,
        n_resamples=n_resamples,
    )


def check_teacher_gate(
    primary: EvalSummary,
    challenger: EvalSummary,
    nll_diff_ci: BootstrapCI,
) -> GateDecision:
    """Apply Section 8.2 teacher challenger acceptance rules."""
    reasons: list[str] = []
    if nll_diff_ci.ci_high > 0.02:
        reasons.append(f"NLL diff 95% upper CI {nll_diff_ci.ci_high:+.4f} > +0.02")
    for lang in ("vi", "en"):
        if lang in primary.choice_accuracy_by_lang and lang in challenger.choice_accuracy_by_lang:
            drop = primary.choice_accuracy_by_lang[lang] - challenger.choice_accuracy_by_lang[lang]
            if drop > 0.015:
                reasons.append(f"Choice {lang} accuracy drop {drop:.4f} > 0.015")
    if primary.noul_brier is not None and challenger.noul_brier is not None:
        inc = challenger.noul_brier - primary.noul_brier
        if inc > 0.01:
            reasons.append(f"Noul Brier increase {inc:+.4f} > +0.01")
    if primary.score_mae is not None and challenger.score_mae is not None:
        inc = challenger.score_mae - primary.score_mae
        if inc > 0.10:
            reasons.append(f"Score MAE increase {inc:+.4f} > +0.10")
    return GateDecision(accepted=len(reasons) == 0, reasons=reasons)


def check_student_gate(
    reference_4b: EvalSummary,
    candidate: EvalSummary,
    *,
    speed_or_cost_reduction: float,
    flip_rate_increase: float = 0.0,
) -> GateDecision:
    """Apply Section 8.3 student selection rules against the best 4B baseline."""
    reasons: list[str] = []
    if reference_4b.choice_accuracy is not None and candidate.choice_accuracy is not None:
        drop = reference_4b.choice_accuracy - candidate.choice_accuracy
        if drop > 0.02:
            reasons.append(f"Overall choice accuracy drop {drop:.4f} > 0.02")
    for lang in ("vi", "en"):
        if lang in reference_4b.choice_accuracy_by_lang and lang in candidate.choice_accuracy_by_lang:
            drop = reference_4b.choice_accuracy_by_lang[lang] - candidate.choice_accuracy_by_lang[lang]
            if drop > 0.03:
                reasons.append(f"Choice {lang} accuracy drop {drop:.4f} > 0.03")
    nll_inc = candidate.six_cell_nll - reference_4b.six_cell_nll
    if nll_inc > 0.03:
        reasons.append(f"6-cell NLL increase {nll_inc:+.4f} > +0.03")
    if reference_4b.noul_brier is not None and candidate.noul_brier is not None:
        inc = candidate.noul_brier - reference_4b.noul_brier
        if inc > 0.01:
            reasons.append(f"Noul Brier increase {inc:+.4f} > +0.01")
    if reference_4b.score_mae is not None and candidate.score_mae is not None:
        inc = candidate.score_mae - reference_4b.score_mae
        if inc > 0.10:
            reasons.append(f"Score MAE increase {inc:+.4f} > +0.10")
    if flip_rate_increase > 0.02:
        reasons.append(f"Permutation top-1 flip increase {flip_rate_increase:+.4f} > +0.02")
    if speed_or_cost_reduction < 0.30:
        reasons.append(f"Speed/cost reduction {speed_or_cost_reduction:.2%} < 30%")
    return GateDecision(accepted=len(reasons) == 0, reasons=reasons)
