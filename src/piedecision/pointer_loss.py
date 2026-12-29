"""p2-b2+ pointer loss: Gold CE + Forward KL + Brier + Log-Space JSD + Ordinal EMD."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from piedecision.distill import CoupledPairSpec, _jsd_from_logp_np

_MASK_LOGIT_FILL = -1e9


@dataclass(frozen=True)
class PointerDistillBatchItem:
    """One training example prepared for masked variable-K p2-b2+ pointer distillation."""

    sample_id: str
    k: int
    teacher_logp_vocab: list[float] | None
    gold_index: int | None
    is_score: bool = False


def build_pointer_padded_arrays(
    items: Sequence[PointerDistillBatchItem],
    *,
    max_k: int | None = None,
    pad_to_batch_size: int | None = None,
) -> dict[str, np.ndarray]:
    """Collate variable-K pointer items into fixed [B, max_K] NumPy arrays with masks."""
    if not items:
        raise ValueError("Cannot collate empty batch")
    resolved_max_k = max_k if max_k is not None else max(it.k for it in items)
    if resolved_max_k < 1:
        raise ValueError(f"max_k must be >= 1, got {resolved_max_k}")

    real_bsz = len(items)
    target_bsz = max(real_bsz, int(pad_to_batch_size)) if pad_to_batch_size is not None else real_bsz
    teacher_logp = np.full((target_bsz, resolved_max_k), _MASK_LOGIT_FILL, dtype=np.float32)
    mask = np.zeros((target_bsz, resolved_max_k), dtype=bool)
    has_teacher = np.zeros(target_bsz, dtype=bool)
    gold_indices = np.full(target_bsz, -1, dtype=np.int64)
    is_score = np.zeros(target_bsz, dtype=bool)

    for i, item in enumerate(items):
        if item.k < 1 or item.k > resolved_max_k:
            raise ValueError(
                f"Item {item.sample_id} has K={item.k} outside [1, {resolved_max_k}]"
            )
        mask[i, : item.k] = True
        is_score[i] = bool(item.is_score)

        if item.teacher_logp_vocab is not None:
            if len(item.teacher_logp_vocab) != item.k:
                raise ValueError(
                    f"Item {item.sample_id} teacher_logp length mismatch: "
                    f"expected {item.k}, got {len(item.teacher_logp_vocab)}"
                )
            teacher_logp[i, : item.k] = item.teacher_logp_vocab
            has_teacher[i] = True

        if item.gold_index is not None:
            if not (0 <= item.gold_index < item.k):
                raise ValueError(
                    f"Item {item.sample_id} gold_index {item.gold_index} out of [0, {item.k})"
                )
            gold_indices[i] = item.gold_index

    out: dict[str, np.ndarray] = {
        "teacher_logp_vocab": teacher_logp,
        "mask": mask,
        "has_teacher": has_teacher,
        "gold_indices": gold_indices,
        "is_score": is_score,
    }
    if pad_to_batch_size is not None:
        row_mask = np.zeros(target_bsz, dtype=bool)
        row_mask[:real_bsz] = True
        out["row_mask"] = row_mask
    return out


def _build_gold_soft_targets_np(
    mask: np.ndarray,
    gold_indices: np.ndarray,
    has_gold: np.ndarray,
    is_score: np.ndarray | None,
    smoothing: float,
) -> np.ndarray:
    """Build exact one-hot or calibrated soft gold distributions (ordinal neighbors for score)."""
    bsz, max_k = mask.shape
    q_gold = np.zeros((bsz, max_k), dtype=np.float64)
    sc = np.asarray(is_score, dtype=bool) if is_score is not None else np.zeros(bsz, dtype=bool)
    eps = float(smoothing)
    eps_score = min(0.20, 2.0 * eps)

    for i in range(bsz):
        if not has_gold[i]:
            continue
        g = int(gold_indices[i])
        if eps <= 0.0:
            q_gold[i, g] = 1.0
            continue
        active_idxs = np.flatnonzero(mask[i])
        k_active = len(active_idxs)
        if k_active <= 1:
            q_gold[i, g] = 1.0
            continue
        if sc[i]:
            neighbors = [nb for nb in (g - 1, g + 1) if 0 <= nb < max_k and mask[i, nb]]
            if neighbors:
                q_gold[i, g] = 1.0 - eps_score
                share = eps_score / len(neighbors)
                for nb in neighbors:
                    q_gold[i, nb] = share
            else:
                q_gold[i, g] = 1.0
        else:
            q_gold[i, active_idxs] = eps / k_active
            q_gold[i, g] += 1.0 - eps
    return q_gold


def _build_gold_soft_targets_torch(
    mask_b: Any,
    safe_gold: Any,
    has_gold: Any,
    is_score_b: Any,
    smoothing: float,
) -> Any:
    """Differentiable-safe FP32 calibrated gold soft targets (ordinal neighbors for score)."""
    import torch

    bsz, max_k = mask_b.shape
    device = mask_b.device
    eps = float(smoothing)
    q_gold = torch.zeros((bsz, max_k), dtype=torch.float32, device=device)
    if eps <= 0.0:
        q_gold.scatter_(1, safe_gold.unsqueeze(-1), has_gold.float().unsqueeze(-1))
        return q_gold

    eps_score = min(0.20, 2.0 * eps)
    pos = torch.arange(max_k, device=device).unsqueeze(0)  # [1, max_k]
    g_col = safe_gold.unsqueeze(1)  # [B, 1]
    k_active = mask_b.float().sum(dim=-1, keepdim=True).clamp(min=1.0)

    # Uniform smoothing for choice/noul
    is_g = (pos == g_col) & mask_b
    q_uniform = torch.where(
        mask_b,
        torch.full_like(q_gold, eps) / k_active,
        torch.zeros_like(q_gold),
    ) + is_g.float() * (1.0 - eps)

    # Ordinal immediate-neighbor smoothing for score
    is_nb = ((pos == g_col - 1) | (pos == g_col + 1)) & mask_b
    n_nb = is_nb.float().sum(dim=-1, keepdim=True)
    has_nb = n_nb > 0.0
    q_score = torch.where(
        has_nb,
        is_g.float() * (1.0 - eps_score) + is_nb.float() * (eps_score / n_nb.clamp(min=1.0)),
        is_g.float(),
    )

    q_mixed = torch.where(is_score_b.unsqueeze(-1), q_score, q_uniform)
    return torch.where(has_gold.unsqueeze(-1), q_mixed, torch.zeros_like(q_mixed))


def compute_pointer_b2_loss_np(
    pointer_logits: np.ndarray,
    mask: np.ndarray,
    *,
    teacher_logp_vocab: np.ndarray | None = None,
    has_teacher: np.ndarray | None = None,
    gold_indices: np.ndarray | None = None,
    coupled_pairs: Sequence[CoupledPairSpec] = (),
    is_score: np.ndarray | None = None,
    temperature: float = 2.0,
    alpha_ce: float = 0.5,
    lambda_brier: float = 0.25,
    lambda_pair: float = 0.35,
    lambda_pair_tv: float = 0.0,
    lambda_emd: float = 0.15,
    gate_wrong_teacher: bool = False,
    gold_label_smoothing: float = 0.0,
    row_mask: np.ndarray | None = None,
    mask_unsupervised_core: bool = False,
) -> dict[str, float]:
    """Reference float64 NumPy implementation of the p2-b2+ pointer loss."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if not (0.0 <= float(gold_label_smoothing) < 0.5):
        raise ValueError(
            f"gold_label_smoothing must be in [0.0, 0.5), got {gold_label_smoothing}"
        )

    logits = np.asarray(pointer_logits, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    if logits.ndim != 2 or m.shape != logits.shape:
        raise ValueError(
            f"Expected matching 2D logits and mask, got {logits.shape} and {m.shape}"
        )

    bsz, max_k = logits.shape
    active_rows = (
        np.asarray(row_mask, dtype=bool)
        if row_mask is not None
        else np.ones(bsz, dtype=bool)
    )
    if active_rows.shape != (bsz,):
        raise ValueError(f"Expected row_mask shape {(bsz,)}, got {active_rows.shape}")
    temp = float(temperature)
    masked_z = np.where(m, logits, _MASK_LOGIT_FILL)
    log_p_1 = masked_z - np.logaddexp.reduce(masked_z, axis=-1)[:, None]
    p = np.where(m, np.exp(log_p_1), 0.0)

    # Gold cross-entropy at T=1.0 (supports calibrated soft gold targets)
    ce = np.zeros(bsz, dtype=np.float64)
    has_gold = np.zeros(bsz, dtype=bool)
    gold_arr = np.full(bsz, -1, dtype=np.int64)
    if gold_indices is not None:
        gold_arr = np.asarray(gold_indices, dtype=np.int64)
        has_gold = (gold_arr >= 0) & active_rows
    q_gold = _build_gold_soft_targets_np(m, gold_arr, has_gold, is_score, gold_label_smoothing)
    if np.any(has_gold):
        ce_soft = -np.sum(np.where(m, q_gold * log_p_1, 0.0), axis=-1)
        ce = np.where(has_gold, ce_soft, 0.0)

    # Masked forward KL at T=temperature (scaled by T^2) and T=1.0 teacher distribution
    kd = np.zeros(bsz, dtype=np.float64)
    use_teacher = np.zeros(bsz, dtype=bool)
    q_teacher_1 = np.zeros((bsz, max_k), dtype=np.float64)
    if teacher_logp_vocab is not None:
        t_lp = np.asarray(teacher_logp_vocab, dtype=np.float64)
        use_teacher = (
            np.asarray(has_teacher, dtype=bool)
            if has_teacher is not None
            else np.ones(bsz, dtype=bool)
        ) & active_rows
        masked_t_1 = np.where(m, t_lp, _MASK_LOGIT_FILL)
        if gate_wrong_teacher and gold_indices is not None:
            teacher_pred = np.argmax(masked_t_1, axis=-1)
            use_teacher = np.where(has_gold, use_teacher & (teacher_pred == gold_arr), use_teacher)

        masked_t = np.where(m, t_lp / temp, _MASK_LOGIT_FILL)
        log_q_t = masked_t - np.logaddexp.reduce(masked_t, axis=-1)[:, None]
        q_t = np.where(m, np.exp(log_q_t), 0.0)

        scaled_z = np.where(m, logits / temp, _MASK_LOGIT_FILL)
        log_p_t = scaled_z - np.logaddexp.reduce(scaled_z, axis=-1)[:, None]

        kl_terms = np.where(m, q_t * (log_q_t - log_p_t), 0.0)
        kd_raw = np.sum(kl_terms, axis=-1) * (temp * temp)
        kd = np.where(use_teacher, kd_raw, 0.0)

        log_q_1 = masked_t_1 - np.logaddexp.reduce(masked_t_1, axis=-1)[:, None]
        q_teacher_1 = np.where(m, np.exp(log_q_1), 0.0)

    both = has_gold & use_teacher
    only_gold = has_gold & (~use_teacher)
    only_kd = (~has_gold) & use_teacher
    core = np.where(
        both,
        alpha_ce * ce + (1.0 - alpha_ce) * kd,
        np.where(only_gold, ce, np.where(only_kd, kd, 0.0)),
    )

    core_rows = active_rows & (has_gold | use_teacher) if mask_unsupervised_core else active_rows
    denom_rows = max(1.0, float(np.sum(core_rows)))
    core_mean = float(np.sum(np.where(core_rows, core, 0.0)) / denom_rows)
    kd_mean = float(np.sum(np.where(core_rows, kd, 0.0)) / denom_rows)
    ce_mean = float(np.sum(np.where(core_rows, ce, 0.0)) / denom_rows)

    # Proper-scoring Brier loss over supervised rows (teacher T=1 softmax, else calibrated gold)
    q_target = np.where(use_teacher[:, None], q_teacher_1, q_gold)
    has_target = use_teacher | has_gold

    brier_per_row = np.sum(np.where(m, (p - q_target) ** 2, 0.0), axis=-1)
    brier_mean = float(np.mean(brier_per_row[has_target])) if np.any(has_target) else 0.0

    # Coupled-pair log-space JSD + Smooth-TV probability gap + monotonicity constraints
    tv_eps = 1e-4

    def _smooth_tv_from_logp_np(lp: np.ndarray, lq: np.ndarray) -> float:
        lp_n = lp - float(np.logaddexp.reduce(lp))
        lq_n = lq - float(np.logaddexp.reduce(lq))
        diff = np.exp(lp_n) - np.exp(lq_n)
        return float(0.5 * np.sum(np.sqrt(diff * diff + tv_eps * tv_eps) - tv_eps))

    pair_losses: list[float] = []
    pair_tvs: list[float] = []
    for spec in coupled_pairs:
        lpa = log_p_1[spec.idx_a, m[spec.idx_a]]
        lpb = log_p_1[spec.idx_b, m[spec.idx_b]]
        if spec.pair_kind == "marginal_event":
            ev = np.asarray(spec.event_mask, dtype=bool)
            lp_ev = float(np.logaddexp.reduce(lpa[ev]))
            lp_not = float(np.logaddexp.reduce(lpa[~ev]))
            lq_der = np.array([lp_ev, lp_not], dtype=np.float64)
            pair_losses.append(_jsd_from_logp_np(lq_der, lpb[:2]))
            pair_tvs.append(_smooth_tv_from_logp_np(lq_der, lpb[:2]))
        elif spec.pair_kind == "subset_renorm":
            idx = list(spec.indices)
            sub_z = logits[spec.idx_a, m[spec.idx_a]][idx]
            lq_proj = sub_z - float(np.logaddexp.reduce(sub_z))
            pair_losses.append(_jsd_from_logp_np(lq_proj, lpb[: len(idx)]))
            pair_tvs.append(_smooth_tv_from_logp_np(lq_proj, lpb[: len(idx)]))
        elif spec.pair_kind == "irrelevant_option":
            idx = list(spec.indices)
            sub_z_b = logits[spec.idx_b, m[spec.idx_b]][idx]
            lq_proj_b = sub_z_b - float(np.logaddexp.reduce(sub_z_b))
            pair_losses.append(_jsd_from_logp_np(lpa[: len(idx)], lq_proj_b))
            pair_tvs.append(_smooth_tv_from_logp_np(lpa[: len(idx)], lq_proj_b))
        elif spec.pair_kind == "permutation_equivariant":
            if len(lpa) != len(lpb):
                raise ValueError(
                    f"permutation_equivariant K mismatch: {len(lpa)} vs {len(lpb)}"
                )
            pair_losses.append(_jsd_from_logp_np(lpa, lpb))
            pair_tvs.append(_smooth_tv_from_logp_np(lpa, lpb))
        elif spec.pair_kind == "partition_merge":
            lq_merged = np.array(
                [float(np.logaddexp.reduce(lpa[list(grp)])) for grp in spec.merge_groups],
                dtype=np.float64,
            )
            pair_losses.append(_jsd_from_logp_np(lq_merged, lpb[: len(spec.merge_groups)]))
            pair_tvs.append(_smooth_tv_from_logp_np(lq_merged, lpb[: len(spec.merge_groups)]))
        elif spec.pair_kind == "monotonic_geq":
            viol = max(0.0, float(np.exp(lpb[0]) - np.exp(lpa[0])))
            pair_losses.append(viol * viol)
            pair_tvs.append(float(math.sqrt(viol * viol + tv_eps * tv_eps) - tv_eps))
        else:
            raise ValueError(f"Unsupported pair_kind: {spec.pair_kind!r}")
    pair_loss_mean = float(np.mean(pair_losses)) if pair_losses else 0.0
    pair_tv_mean = float(np.mean(pair_tvs)) if pair_tvs else 0.0

    # Ordinal EMD on score rows with K >= 2 and an available target
    emd_losses: list[float] = []
    if is_score is not None:
        sc = np.asarray(is_score, dtype=bool)
        for i in range(bsz):
            if not (sc[i] and has_target[i]):
                continue
            active_m = m[i]
            if int(np.sum(active_m)) < 2:
                continue
            cdf_p = np.cumsum(p[i, active_m])[:-1]
            cdf_q = np.cumsum(q_target[i, active_m])[:-1]
            emd_losses.append(float(np.mean((cdf_p - cdf_q) ** 2)))
    emd_loss_mean = float(np.mean(emd_losses)) if emd_losses else 0.0

    total_loss = (
        core_mean
        + float(lambda_brier) * brier_mean
        + float(lambda_pair) * pair_loss_mean
        + float(lambda_pair_tv) * pair_tv_mean
        + float(lambda_emd) * emd_loss_mean
    )
    return {
        "loss": total_loss,
        "core_mean": core_mean,
        "kd_mean": kd_mean,
        "ce_mean": ce_mean,
        "brier_mean": brier_mean,
        "pair_loss_mean": pair_loss_mean,
        "emd_loss_mean": emd_loss_mean,
    }


def compute_pointer_b2_loss_torch(
    pointer_logits: Any,
    mask: Any,
    *,
    teacher_logp_vocab: Any | None = None,
    has_teacher: Any | None = None,
    gold_indices: Any | None = None,
    coupled_pairs: Sequence[CoupledPairSpec] = (),
    is_score: Any | None = None,
    temperature: float = 2.0,
    alpha_ce: float = 0.5,
    lambda_brier: float = 0.25,
    lambda_pair: float = 0.35,
    lambda_pair_tv: float = 0.0,
    lambda_emd: float = 0.15,
    gate_wrong_teacher: bool = False,
    gold_label_smoothing: float = 0.0,
    row_mask: Any | None = None,
    mask_unsupervised_core: bool = False,
    detach_unsupervised_pair_anchor: bool = False,
) -> dict[str, Any]:
    """Differentiable PyTorch FP32 implementation of the p2-b2+ pointer loss (zero-sync & static-shape)."""
    import torch

    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if not (0.0 <= float(gold_label_smoothing) < 0.5):
        raise ValueError(
            f"gold_label_smoothing must be in [0.0, 0.5), got {gold_label_smoothing}"
        )

    logits_f32 = pointer_logits.float()
    mask_b = mask.bool()
    if logits_f32.ndim != 2 or mask_b.shape != logits_f32.shape:
        raise ValueError(
            f"Expected matching 2D logits and mask, got {tuple(logits_f32.shape)} "
            f"and {tuple(mask_b.shape)}"
        )

    bsz, max_k = logits_f32.shape
    device = logits_f32.device
    active_rows = (
        row_mask.bool() if row_mask is not None else torch.ones(bsz, dtype=torch.bool, device=device)
    )
    if active_rows.shape != (bsz,):
        raise ValueError(f"Expected row_mask shape {(bsz,)}, got {tuple(active_rows.shape)}")
    temp = float(temperature)
    neg_large = torch.tensor(_MASK_LOGIT_FILL, dtype=torch.float32, device=device)

    masked_z = torch.where(mask_b, logits_f32, neg_large)
    log_p_1 = masked_z - torch.logsumexp(masked_z, dim=-1, keepdim=True)
    p = torch.where(mask_b, torch.exp(log_p_1), torch.zeros_like(log_p_1))

    # Gold cross-entropy at T=1.0 (supports calibrated soft gold targets)
    ce = torch.zeros(bsz, dtype=torch.float32, device=device)
    has_gold = torch.zeros(bsz, dtype=torch.bool, device=device)
    safe_gold = torch.zeros(bsz, dtype=torch.long, device=device)
    gold_t: Any = None
    if gold_indices is not None:
        gold_t = gold_indices.long()
        has_gold = (gold_t >= 0) & active_rows
        safe_gold = gold_t.clamp(min=0)
    is_score_b = (
        is_score.bool() & active_rows
        if is_score is not None
        else torch.zeros(bsz, dtype=torch.bool, device=device)
    )
    q_gold = _build_gold_soft_targets_torch(
        mask_b, safe_gold, has_gold, is_score_b, gold_label_smoothing
    )
    if gold_indices is not None:
        ce_soft = -torch.where(mask_b, q_gold * log_p_1, torch.zeros_like(log_p_1)).sum(dim=-1)
        ce = torch.where(has_gold, ce_soft, torch.zeros_like(ce_soft))

    # Masked forward KL at T=temperature (scaled by T^2) and T=1.0 teacher distribution
    kd = torch.zeros(bsz, dtype=torch.float32, device=device)
    use_teacher = torch.zeros(bsz, dtype=torch.bool, device=device)
    q_teacher_1 = torch.zeros((bsz, max_k), dtype=torch.float32, device=device)
    if teacher_logp_vocab is not None:
        t_lp = teacher_logp_vocab.float().detach()
        use_teacher = (
            has_teacher.bool()
            if has_teacher is not None
            else torch.ones(bsz, dtype=torch.bool, device=device)
        ) & active_rows
        masked_t_1 = torch.where(mask_b, t_lp, neg_large)
        if gate_wrong_teacher and gold_t is not None:
            teacher_pred = masked_t_1.argmax(dim=-1)
            use_teacher = torch.where(has_gold, use_teacher & (teacher_pred == gold_t), use_teacher)

        masked_t = torch.where(mask_b, t_lp / temp, neg_large)
        log_q_t = masked_t - torch.logsumexp(masked_t, dim=-1, keepdim=True)
        q_t = torch.where(mask_b, torch.exp(log_q_t), torch.zeros_like(q_t_zero := torch.zeros_like(log_q_t)))

        scaled_z = torch.where(mask_b, logits_f32 / temp, neg_large)
        log_p_t = scaled_z - torch.logsumexp(scaled_z, dim=-1, keepdim=True)

        kl_terms = torch.where(mask_b, q_t * (log_q_t - log_p_t), q_t_zero)
        kd_raw = kl_terms.sum(dim=-1) * (temp * temp)
        kd = torch.where(use_teacher, kd_raw, torch.zeros_like(kd_raw))

        log_q_1 = masked_t_1 - torch.logsumexp(masked_t_1, dim=-1, keepdim=True)
        q_teacher_1 = torch.where(mask_b, torch.exp(log_q_1), q_t_zero)

    both = has_gold & use_teacher
    only_gold = has_gold & (~use_teacher)
    only_kd = (~has_gold) & use_teacher
    core = torch.where(
        both,
        alpha_ce * ce + (1.0 - alpha_ce) * kd,
        torch.where(only_gold, ce, torch.where(only_kd, kd, torch.zeros_like(ce))),
    )
    core_rows = (active_rows & (has_gold | use_teacher)) if mask_unsupervised_core else active_rows
    core_rows_f = core_rows.float()
    denom_rows = core_rows_f.sum().clamp(min=1.0)
    core_mean = (core * core_rows_f).sum() / denom_rows
    kd_mean = (kd * core_rows_f).sum() / denom_rows
    ce_mean = (ce * core_rows_f).sum() / denom_rows

    # Proper-scoring Brier loss over supervised rows (zero host sync, static shape)
    q_target = torch.where(use_teacher.unsqueeze(-1), q_teacher_1, q_gold)
    has_target = use_teacher | has_gold

    brier_per_row = torch.where(mask_b, (p - q_target) ** 2, torch.zeros_like(p)).sum(dim=-1)
    has_target_f = has_target.float()
    brier_mean = (brier_per_row * has_target_f).sum() / has_target_f.sum().clamp(min=1.0)

    # Coupled-pair log-space JSD + Smooth-TV probability gap + monotonicity (static-shape, zero .item())
    ln2 = math.log(2.0)
    tv_eps = 1e-4

    def _jsd_and_tv_logp_t(lp: Any, lq: Any) -> tuple[Any, Any]:
        lp_n = lp - torch.logsumexp(lp, dim=-1, keepdim=True)
        lq_n = lq - torch.logsumexp(lq, dim=-1, keepdim=True)
        lm = torch.logaddexp(lp_n, lq_n) - ln2
        p_a = torch.exp(lp_n)
        q_b = torch.exp(lq_n)
        t1 = p_a * (lp_n - lm).clamp(min=-80.0, max=ln2)
        t2 = q_b * (lq_n - lm).clamp(min=-80.0, max=ln2)
        jsd = (0.5 * (t1.sum() + t2.sum())).clamp(min=0.0)
        diff = p_a - q_b
        tv = 0.5 * (torch.sqrt(diff * diff + (tv_eps * tv_eps)) - tv_eps).sum()
        return jsd, tv.clamp(min=0.0)

    def _jsd_and_tv_logp_masked_t(lp: Any, lq: Any, m_row: Any) -> tuple[Any, Any]:
        lp_m = torch.where(m_row, lp, neg_large)
        lq_m = torch.where(m_row, lq, neg_large)
        lp_n = lp_m - torch.logsumexp(lp_m, dim=-1, keepdim=True)
        lq_n = lq_m - torch.logsumexp(lq_m, dim=-1, keepdim=True)
        lm = torch.logaddexp(lp_n, lq_n) - ln2
        zeros = torch.zeros_like(lp_n)
        p_a = torch.where(m_row, torch.exp(lp_n), zeros)
        q_b = torch.where(m_row, torch.exp(lq_n), zeros)
        t1 = torch.where(m_row, p_a * (lp_n - lm).clamp(min=-80.0, max=ln2), zeros)
        t2 = torch.where(m_row, q_b * (lq_n - lm).clamp(min=-80.0, max=ln2), zeros)
        jsd = (0.5 * (t1.sum() + t2.sum())).clamp(min=0.0)
        diff = p_a - q_b
        tv_terms = torch.where(m_row, torch.sqrt(diff * diff + (tv_eps * tv_eps)) - tv_eps, zeros)
        return jsd, (0.5 * tv_terms.sum()).clamp(min=0.0)

    def _maybe_detach_anchor(tensor: Any, idx_a: int, idx_b: int) -> Any:
        if not detach_unsupervised_pair_anchor:
            return tensor
        # Zero-sync conditional detach: protect supervised base idx_a from untrained probe_only idx_b.
        should_detach = has_target[idx_a] & (~has_target[idx_b])
        return torch.where(should_detach, tensor.detach(), tensor)

    pair_terms: list[Any] = []
    pair_tv_terms: list[Any] = []
    for spec in coupled_pairs:
        if spec.pair_kind == "marginal_event":
            k_a = len(spec.event_mask)
            ev_t = torch.tensor(spec.event_mask, dtype=torch.bool, device=device)
            lpa_k = log_p_1[spec.idx_a, :k_a]
            lp_ev = torch.logsumexp(torch.where(ev_t, lpa_k, neg_large), dim=-1)
            lp_not = torch.logsumexp(torch.where(~ev_t, lpa_k, neg_large), dim=-1)
            lq_der = _maybe_detach_anchor(torch.stack([lp_ev, lp_not]), spec.idx_a, spec.idx_b)
            jsd_v, tv_v = _jsd_and_tv_logp_t(lq_der, log_p_1[spec.idx_b, :2])
            pair_terms.append(jsd_v)
            pair_tv_terms.append(tv_v)
        elif spec.pair_kind == "subset_renorm":
            idx_t = torch.tensor(spec.indices, dtype=torch.long, device=device)
            sub_z = masked_z[spec.idx_a].index_select(0, idx_t)
            lq_proj = _maybe_detach_anchor(
                sub_z - torch.logsumexp(sub_z, dim=-1, keepdim=True), spec.idx_a, spec.idx_b
            )
            jsd_v, tv_v = _jsd_and_tv_logp_t(lq_proj, log_p_1[spec.idx_b, : len(spec.indices)])
            pair_terms.append(jsd_v)
            pair_tv_terms.append(tv_v)
        elif spec.pair_kind == "irrelevant_option":
            idx_t = torch.tensor(spec.indices, dtype=torch.long, device=device)
            sub_z_b = masked_z[spec.idx_b].index_select(0, idx_t)
            lq_proj_b = sub_z_b - torch.logsumexp(sub_z_b, dim=-1, keepdim=True)
            lpa_eff = _maybe_detach_anchor(
                log_p_1[spec.idx_a, : len(spec.indices)], spec.idx_a, spec.idx_b
            )
            jsd_v, tv_v = _jsd_and_tv_logp_t(lpa_eff, lq_proj_b)
            pair_terms.append(jsd_v)
            pair_tv_terms.append(tv_v)
        elif spec.pair_kind == "permutation_equivariant":
            m_pair = mask_b[spec.idx_a] & mask_b[spec.idx_b]
            lpa_eff = _maybe_detach_anchor(log_p_1[spec.idx_a], spec.idx_a, spec.idx_b)
            jsd_v, tv_v = _jsd_and_tv_logp_masked_t(lpa_eff, log_p_1[spec.idx_b], m_pair)
            pair_terms.append(jsd_v)
            pair_tv_terms.append(tv_v)
        elif spec.pair_kind == "partition_merge":
            merged_lps = [
                torch.logsumexp(
                    log_p_1[spec.idx_a].index_select(
                        0, torch.tensor(grp, dtype=torch.long, device=device)
                    ),
                    dim=-1,
                )
                for grp in spec.merge_groups
            ]
            lq_merged = _maybe_detach_anchor(torch.stack(merged_lps), spec.idx_a, spec.idx_b)
            jsd_v, tv_v = _jsd_and_tv_logp_t(lq_merged, log_p_1[spec.idx_b, : len(spec.merge_groups)])
            pair_terms.append(jsd_v)
            pair_tv_terms.append(tv_v)
        elif spec.pair_kind == "monotonic_geq":
            pa_0 = _maybe_detach_anchor(torch.exp(log_p_1[spec.idx_a, 0]), spec.idx_a, spec.idx_b)
            viol = torch.relu(torch.exp(log_p_1[spec.idx_b, 0]) - pa_0)
            pair_terms.append(viol * viol)
            pair_tv_terms.append(
                (torch.sqrt(viol * viol + (tv_eps * tv_eps)) - tv_eps).clamp(min=0.0)
            )
        else:
            raise ValueError(f"Unsupported pair_kind: {spec.pair_kind!r}")

    if pair_terms:
        pair_loss_mean = torch.stack(pair_terms).mean()
        pair_tv_mean = torch.stack(pair_tv_terms).mean()
    else:
        pair_loss_mean = torch.tensor(0.0, dtype=torch.float32, device=device)
        pair_tv_mean = torch.tensor(0.0, dtype=torch.float32, device=device)

    # Vectorized Ordinal EMD on score rows with K >= 2 and an available target (zero host sync!)
    k_active = mask_b.long().sum(dim=-1)
    valid_emd = is_score_b & has_target & (k_active >= 2)
    cdf_p = torch.cumsum(p, dim=-1)
    cdf_q = torch.cumsum(q_target, dim=-1)
    cum_valid = mask_b.long().cumsum(dim=-1)
    cdf_mask = mask_b & (cum_valid < k_active.unsqueeze(-1))
    row_emd = torch.where(
        cdf_mask, (cdf_p - cdf_q) ** 2, torch.zeros_like(cdf_p)
    ).sum(dim=-1) / (k_active - 1).clamp(min=1).float()
    valid_emd_f = valid_emd.float()
    emd_loss_mean = (row_emd * valid_emd_f).sum() / valid_emd_f.sum().clamp(min=1.0)

    total_loss = core_mean
    if lambda_brier != 0.0:
        total_loss = total_loss + float(lambda_brier) * brier_mean
    if lambda_pair != 0.0:
        total_loss = total_loss + float(lambda_pair) * pair_loss_mean
    if lambda_pair_tv != 0.0:
        total_loss = total_loss + float(lambda_pair_tv) * pair_tv_mean
    if lambda_emd != 0.0:
        total_loss = total_loss + float(lambda_emd) * emd_loss_mean

    return {
        "loss": total_loss,
        "core_mean": core_mean.detach(),
        "kd_mean": kd_mean.detach(),
        "ce_mean": ce_mean.detach(),
        "brier_mean": brier_mean.detach(),
        "pair_loss_mean": pair_loss_mean.detach(),
        "emd_loss_mean": emd_loss_mean.detach(),
    }
