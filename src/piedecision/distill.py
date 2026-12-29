"""Decision B1 distillation batching, Qwen3.5 LoRA module resolver, and PyTorch loss implementation."""

from __future__ import annotations

import importlib.util
import math
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

ATTENTION_LEAF_NAMES = frozenset({"q_proj", "k_proj", "v_proj", "o_proj"})
DELTANET_LEAF_NAMES = frozenset(
    {"in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "in_proj_ba", "out_proj"}
)
MLP_LEAF_NAMES = frozenset({"gate_proj", "up_proj", "down_proj"})


@dataclass(frozen=True)
class LoRATargetPlan:
    """Resolved text-only LoRA target module plan for hybrid Qwen3.5 backbones."""

    matched_module_paths: list[str]
    target_leaf_names: list[str]
    counts_by_group: dict[str, int]


@dataclass(frozen=True)
class DistillBatchItem:
    """One training example prepared for masked variable-K B1/B2 distillation."""

    sample_id: str
    code_token_ids: list[int]
    teacher_logp_vocab: list[float] | None
    gold_index: int | None
    is_score: bool = False


@dataclass(frozen=True)
class CoupledPairSpec:
    """Differentiable metamorphic coherence constraint coupling rows (idx_a, idx_b) in a batch.

    - `marginal_event`: sum of row a probabilities over `event_mask` equals row b's P(true).
      Covers noul_negation, choice_indicator, choice_complement, score_cumulative, score_complement.
    - `subset_renorm`: row a probabilities restricted to `indices` and renormalized equal row b.
      Covers remove_option_iia and option_closure / pairwise_iia (Luce's Choice Axiom).
    - `permutation_equivariant`: row a and row b are the same question rendered under two distinct
      option permutations; canonical distributions must match (`JSD(p_a || p_b)`).
    - `partition_merge`: row b merges row a's options according to `merge_groups`; each merged
      option's probability equals the sum of its constituent options in row a.
    - `irrelevant_option`: row b adds an irrelevant distractor to row a; row b's logits restricted
      to `indices` (the original option positions in row b) and renormalized match row a.
    - `monotonic_geq`: row a is logically weaker than row b (two Noul rows); enforces
      `p_a(true) >= p_b(true)` via squared hinge penalty `max(0, p_b(true) - p_a(true))^2`.
    """

    pair_kind: Literal[
        "marginal_event",
        "subset_renorm",
        "permutation_equivariant",
        "partition_merge",
        "irrelevant_option",
        "monotonic_geq",
    ]
    idx_a: int
    idx_b: int
    event_mask: tuple[bool, ...] = ()
    indices: tuple[int, ...] = ()
    merge_groups: tuple[tuple[int, ...], ...] = ()


def resolve_lora_target_modules(
    module_names: Iterable[str],
    *,
    include_mlp: bool = True,
    exclude_substrings: Sequence[str] = ("vision", "visual"),
) -> LoRATargetPlan:
    """Inspect model.named_modules() paths and select text-only Attention, Gated DeltaNet, and MLP projections."""
    matched: list[str] = []
    leaf_set: set[str] = set()
    counts = {
        "attention": 0,
        "gated_deltanet": 0,
        "mlp": 0,
        "excluded_vision": 0,
    }
    lowered_excludes = tuple(s.lower() for s in exclude_substrings)

    for path in module_names:
        if not path:
            continue
        leaf = path.rsplit(".", 1)[-1]
        is_candidate = (
            leaf in ATTENTION_LEAF_NAMES
            or leaf in DELTANET_LEAF_NAMES
            or (include_mlp and leaf in MLP_LEAF_NAMES)
        )
        if not is_candidate:
            continue

        low_path = path.lower()
        if any(sub in low_path for sub in lowered_excludes):
            counts["excluded_vision"] += 1
            continue

        matched.append(path)
        leaf_set.add(leaf)
        if leaf in ATTENTION_LEAF_NAMES:
            counts["attention"] += 1
        elif leaf in DELTANET_LEAF_NAMES:
            counts["gated_deltanet"] += 1
        elif leaf in MLP_LEAF_NAMES:
            counts["mlp"] += 1

    return LoRATargetPlan(
        matched_module_paths=matched,
        target_leaf_names=sorted(leaf_set),
        counts_by_group=counts,
    )


def build_padded_batch_arrays(
    items: Sequence[DistillBatchItem],
    *,
    max_k: int | None = None,
) -> dict[str, np.ndarray]:
    """Collate variable-K items into fixed [B, max_K] NumPy arrays with explicit boolean masks."""
    if not items:
        raise ValueError("Cannot collate empty batch")
    resolved_max_k = max_k or max(len(it.code_token_ids) for it in items)
    bsz = len(items)

    code_ids = np.zeros((bsz, resolved_max_k), dtype=np.int64)
    teacher_logp = np.full((bsz, resolved_max_k), -1e9, dtype=np.float32)
    mask = np.zeros((bsz, resolved_max_k), dtype=bool)
    has_teacher = np.zeros(bsz, dtype=bool)
    gold_indices = np.full(bsz, -1, dtype=np.int64)

    for i, item in enumerate(items):
        k = len(item.code_token_ids)
        if k > resolved_max_k:
            raise ValueError(f"Item {item.sample_id} has K={k} > max_k={resolved_max_k}")
        code_ids[i, :k] = item.code_token_ids
        mask[i, :k] = True
        if item.teacher_logp_vocab is not None:
            if len(item.teacher_logp_vocab) != k:
                raise ValueError(f"Item {item.sample_id} teacher_logp length mismatch")
            teacher_logp[i, :k] = item.teacher_logp_vocab
            has_teacher[i] = True
        if item.gold_index is not None:
            if not (0 <= item.gold_index < k):
                raise ValueError(f"Item {item.sample_id} gold_index {item.gold_index} out of [0, {k})")
            gold_indices[i] = item.gold_index

    return {
        "code_token_ids": code_ids,
        "teacher_logp_vocab": teacher_logp,
        "mask": mask,
        "has_teacher": has_teacher,
        "gold_indices": gold_indices,
    }


def verify_qwen35_kernels() -> dict[str, bool]:
    """Check whether fast Gated DeltaNet CUDA/Triton kernels (causal_conv1d, fla-core) are usable."""
    has_c1d = False
    if importlib.util.find_spec("causal_conv1d") is not None:
        try:
            c1d_mod = importlib.import_module("causal_conv1d")
            has_c1d = hasattr(c1d_mod, "causal_conv1d_fn")
        except Exception:
            has_c1d = False
    has_fla = importlib.util.find_spec("fla") is not None
    has_fla_gdr = False
    if has_fla:
        try:
            mod = importlib.import_module("fla.ops.gated_delta_rule")
            has_fla_gdr = hasattr(mod, "chunk_gated_delta_rule")
        except Exception:
            has_fla_gdr = False
    return {
        "causal_conv1d": has_c1d,
        "fla": has_fla,
        "fla_gated_delta_rule": has_fla_gdr,
    }


def compute_b1_distillation_loss_torch(
    full_last_logits: Any,
    code_token_ids: Any,
    mask: Any,
    *,
    teacher_logp_vocab: Any | None = None,
    has_teacher: Any | None = None,
    gold_indices: Any | None = None,
    temperature: float = 2.0,
    alpha_ce: float = 0.5,
    valid_mass_weight: float = 0.05,
    teacher_wrong_ce_only: bool = False,
) -> dict[str, Any]:
    """Differentiable PyTorch implementation of Decision B1 masked variable-K loss.

    Computes:
    - Forward KL on K gathered canonical code logits at temperature T (scaled by T^2)
      using masked log-softmax + torch.where so padded columns NEVER trigger 0 * -inf = NaN.
    - Cross-entropy at T=1 on gold-labeled rows (`gold_indices >= 0`).
    - Auxiliary valid_mass regularization: `valid_mass_weight * (-log(valid_mass))` computed
      directly against the full-vocabulary logsumexp so the LM head keeps mass on valid codes.
    """
    import torch

    logits_f32 = full_last_logits.float()  # [B, V]
    lse_full = torch.logsumexp(logits_f32, dim=-1, keepdim=True)  # [B, 1]
    gathered_logits = logits_f32.gather(1, code_token_ids)  # [B, max_K]
    gathered_vocab_logp = gathered_logits - lse_full  # [B, max_K]

    neg_large = torch.tensor(-1e9, dtype=torch.float32, device=logits_f32.device)
    masked_z = torch.where(mask, gathered_logits, neg_large)

    # Student valid_mass penalty: -log(sum_{k in active} P_vocab(c_k))
    masked_vocab_logp = torch.where(mask, gathered_vocab_logp, neg_large)
    log_valid_mass = torch.logsumexp(masked_vocab_logp, dim=-1).clamp(max=0.0)  # [B]
    valid_mass_reg = (-log_valid_mass) * float(valid_mass_weight)

    # CE loss on T=1 masked logits for gold-labeled samples
    log_p_1 = masked_z - torch.logsumexp(masked_z, dim=-1, keepdim=True)
    bsz = logits_f32.shape[0]
    ce = torch.zeros(bsz, dtype=torch.float32, device=logits_f32.device)
    has_gold = torch.zeros(bsz, dtype=torch.bool, device=logits_f32.device)
    if gold_indices is not None:
        has_gold = gold_indices >= 0
        safe_gold = gold_indices.clamp(min=0)
        picked_logp = log_p_1.gather(1, safe_gold.unsqueeze(-1)).squeeze(-1)
        ce = torch.where(has_gold, -picked_logp, torch.zeros_like(picked_logp))

    # Forward KL on temperature T for teacher-labeled samples
    kd = torch.zeros(bsz, dtype=torch.float32, device=logits_f32.device)
    use_teacher = torch.zeros(bsz, dtype=torch.bool, device=logits_f32.device)
    if teacher_logp_vocab is not None:
        t_lp = teacher_logp_vocab.float().detach()
        masked_t = torch.where(mask, t_lp / temperature, neg_large)
        log_q = masked_t - torch.logsumexp(masked_t, dim=-1, keepdim=True)
        q = torch.where(mask, torch.exp(log_q), torch.zeros_like(log_q))

        scaled_z = torch.where(mask, gathered_logits / temperature, neg_large)
        log_p_t = scaled_z - torch.logsumexp(scaled_z, dim=-1, keepdim=True)

        kl_terms = torch.where(mask, q * (log_q - log_p_t), torch.zeros_like(q))
        kd_raw = kl_terms.sum(dim=-1) * (temperature * temperature)
        if has_teacher is not None:
            use_teacher = has_teacher.bool()
        else:
            use_teacher = torch.ones(bsz, dtype=torch.bool, device=logits_f32.device)

        if teacher_wrong_ce_only and gold_indices is not None:
            teacher_pred = torch.where(mask, t_lp, neg_large).argmax(dim=-1)
            teacher_agrees = teacher_pred == gold_indices
            use_teacher = torch.where(has_gold, use_teacher & teacher_agrees, use_teacher)

        kd = torch.where(use_teacher, kd_raw, torch.zeros_like(kd_raw))

    # Mix CE and KD depending on per-row signal availability
    both = has_gold & use_teacher
    only_gold = has_gold & (~use_teacher)
    only_kd = (~has_gold) & use_teacher

    core = torch.where(
        both,
        alpha_ce * ce + (1.0 - alpha_ce) * kd,
        torch.where(only_gold, ce, torch.where(only_kd, kd, torch.zeros_like(ce))),
    )
    total = core + valid_mass_reg
    return {
        "loss": total.mean(),
        "total_per_sample": total,
        "kd_mean": kd.mean().detach(),
        "ce_mean": ce.mean().detach(),
        "valid_mass_mean": torch.exp(log_valid_mass).mean().detach(),
        "valid_mass_reg_mean": valid_mass_reg.mean().detach(),
    }


def derive_partner_teacher_logp(
    base_teacher_logp: np.ndarray | Sequence[float],
    *,
    pair_kind: Literal[
        "marginal_event",
        "subset_renorm",
        "permutation_equivariant",
        "partition_merge",
        "irrelevant_option",
        "monotonic_geq",
    ],
    event_mask: Sequence[bool] | None = None,
    keep_indices: Sequence[int] | None = None,
    merge_groups: Sequence[Sequence[int]] | None = None,
    extended_k: int | None = None,
    eps: float = 1e-7,
) -> np.ndarray:
    """Derive exact Bayes/Kolmogorov-coherent teacher logprobs for a metamorphic partner row."""
    arr = np.asarray(base_teacher_logp, dtype=np.float64)
    shifted = arr - float(np.max(arr))
    probs = np.exp(shifted)
    probs = probs / float(np.sum(probs))

    if pair_kind == "marginal_event":
        if event_mask is None or len(event_mask) != len(probs):
            raise ValueError("marginal_event requires event_mask matching base option count")
        m = np.asarray(event_mask, dtype=bool)
        p_event = float(np.clip(np.sum(probs[m]), eps, 1.0 - eps))
        return np.array([math.log(p_event), math.log(1.0 - p_event)], dtype=np.float32)

    if pair_kind == "subset_renorm":
        if keep_indices is None or len(keep_indices) < 2:
            raise ValueError("subset_renorm requires at least 2 keep_indices")
        idx = list(keep_indices)
        sub = np.clip(probs[idx], eps, 1.0)
        sub = sub / float(np.sum(sub))
        return np.log(sub).astype(np.float32)

    if pair_kind == "permutation_equivariant":
        clipped = np.clip(probs, eps, 1.0)
        clipped = clipped / float(np.sum(clipped))
        return np.log(clipped).astype(np.float32)

    if pair_kind == "partition_merge":
        if not merge_groups or len(merge_groups) < 2:
            raise ValueError("partition_merge requires at least 2 merge_groups")
        flat = [i for grp in merge_groups for i in grp]
        if sorted(flat) != list(range(len(probs))):
            raise ValueError(
                f"partition_merge groups {merge_groups!r} must partition 0..{len(probs) - 1}"
            )
        merged = np.array(
            [max(float(np.sum(probs[list(grp)])), eps) for grp in merge_groups],
            dtype=np.float64,
        )
        merged = merged / float(np.sum(merged))
        return np.log(merged).astype(np.float32)

    if pair_kind == "irrelevant_option":
        if keep_indices is None or len(keep_indices) != len(probs):
            raise ValueError("irrelevant_option requires keep_indices matching base option count")
        target_k = int(extended_k) if extended_k is not None else len(probs) + 1
        if target_k <= len(probs):
            raise ValueError(
                f"irrelevant_option extended_k ({target_k}) must exceed base K ({len(probs)})"
            )
        ext = np.full(target_k, eps, dtype=np.float64)
        for src_i, dst_i in enumerate(keep_indices):
            ext[int(dst_i)] = max(float(probs[src_i]), eps)
        ext = ext / float(np.sum(ext))
        return np.log(ext).astype(np.float32)

    if pair_kind == "monotonic_geq":
        raise ValueError(
            "monotonic_geq partners carry exact gold labels and do not derive partner teacher logp"
        )

    raise ValueError(f"Unsupported pair_kind: {pair_kind!r}")


def build_coupled_pair_specs(
    batch_samples: Sequence[Any],
    pos_in_mb: dict[str, int],
) -> list[CoupledPairSpec]:
    """Build CoupledPairSpec entries for every active (base, partner) pair present in a micro-batch."""
    specs: list[CoupledPairSpec] = []
    for local_b, s in enumerate(batch_samples):
        b2_meta = (getattr(s, "metadata", None) or {}).get("b2_pair")
        if not isinstance(b2_meta, dict):
            continue
        base_id = str(b2_meta["base_sample_id"])
        if base_id not in pos_in_mb:
            continue
        local_a = pos_in_mb[base_id]
        pk = b2_meta["pair_kind"]
        if pk == "marginal_event":
            specs.append(
                CoupledPairSpec(
                    pair_kind="marginal_event",
                    idx_a=local_a,
                    idx_b=local_b,
                    event_mask=tuple(bool(x) for x in b2_meta["event_mask"]),
                )
            )
        elif pk == "subset_renorm":
            specs.append(
                CoupledPairSpec(
                    pair_kind="subset_renorm",
                    idx_a=local_a,
                    idx_b=local_b,
                    indices=tuple(int(x) for x in b2_meta["keep_indices"]),
                )
            )
        elif pk == "permutation_equivariant":
            specs.append(
                CoupledPairSpec(
                    pair_kind="permutation_equivariant",
                    idx_a=local_a,
                    idx_b=local_b,
                )
            )
        elif pk == "partition_merge":
            specs.append(
                CoupledPairSpec(
                    pair_kind="partition_merge",
                    idx_a=local_a,
                    idx_b=local_b,
                    merge_groups=tuple(tuple(int(x) for x in grp) for grp in b2_meta["merge_groups"]),
                )
            )
        elif pk == "irrelevant_option":
            specs.append(
                CoupledPairSpec(
                    pair_kind="irrelevant_option",
                    idx_a=local_a,
                    idx_b=local_b,
                    indices=tuple(int(x) for x in b2_meta["keep_indices"]),
                )
            )
        elif pk == "monotonic_geq":
            specs.append(
                CoupledPairSpec(
                    pair_kind="monotonic_geq",
                    idx_a=local_a,
                    idx_b=local_b,
                )
            )
        else:
            raise ValueError(f"Unsupported b2_pair pair_kind: {pk!r}")
    return specs


def plan_paired_micro_batches(
    sample_ids: Sequence[str],
    pair_links: Sequence[tuple[str, str]],
    *,
    micro_batch_size: int,
    seed: int = 17,
) -> list[list[str]]:
    """Group coupled (base, partner) pairs into atomic units and pack micro-batches cleanly."""
    if micro_batch_size < 2:
        raise ValueError(f"micro_batch_size must be >= 2 for paired batching, got {micro_batch_size}")

    present = set(sample_ids)
    paired_members: set[str] = set()
    units: list[list[str]] = []

    for a, b in pair_links:
        if a in present and b in present and a != b and a not in paired_members and b not in paired_members:
            units.append([a, b])
            paired_members.add(a)
            paired_members.add(b)

    for sid in sample_ids:
        if sid not in paired_members:
            units.append([sid])

    rng = random.Random(seed)
    rng.shuffle(units)

    batches: list[list[str]] = []
    cur: list[str] = []
    for unit in units:
        if len(cur) + len(unit) > micro_batch_size:
            if cur:
                batches.append(cur)
            cur = list(unit)
        else:
            cur.extend(unit)
    if cur:
        batches.append(cur)
    return batches


def _jsd_from_logp_np(log_p: np.ndarray, log_q: np.ndarray) -> float:
    """Numerically exact Jensen-Shannon divergence in [0, ln 2] directly from log-probabilities."""
    lp = np.asarray(log_p, dtype=np.float64)
    lp = lp - float(np.logaddexp.reduce(lp))
    lq = np.asarray(log_q, dtype=np.float64)
    lq = lq - float(np.logaddexp.reduce(lq))
    lm = np.logaddexp(lp, lq) - math.log(2.0)
    p = np.exp(lp)
    q = np.exp(lq)
    # Use np.where(p > 0) so extreme -inf * 0 never yields NaN
    t1 = np.where(p > 0.0, p * (lp - lm), 0.0)
    t2 = np.where(q > 0.0, q * (lq - lm), 0.0)
    return float(max(0.0, 0.5 * (np.sum(t1) + np.sum(t2))))


def compute_b2_coupled_loss_np(
    student_option_logits: np.ndarray,
    mask: np.ndarray,
    coupled_pairs: Sequence[CoupledPairSpec],
    *,
    target_logp: np.ndarray | None = None,
    is_score: np.ndarray | None = None,
) -> dict[str, float]:
    """Reference float64 NumPy math for log-space JSD coupled-pair consistency and ordinal EMD loss."""
    z = np.asarray(student_option_logits, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    bsz = z.shape[0]

    logp_list: list[np.ndarray] = []
    probs_list: list[np.ndarray] = []
    for i in range(bsz):
        active_z = z[i, m[i]]
        lp = active_z - float(np.logaddexp.reduce(active_z))
        logp_list.append(lp)
        probs_list.append(np.exp(lp))

    pair_losses: list[float] = []
    for spec in coupled_pairs:
        lpa = logp_list[spec.idx_a]
        lpb = logp_list[spec.idx_b]
        if spec.pair_kind == "marginal_event":
            ev = np.asarray(spec.event_mask, dtype=bool)
            lp_ev = float(np.logaddexp.reduce(lpa[ev]))
            lp_not = float(np.logaddexp.reduce(lpa[~ev]))
            lq_der = np.array([lp_ev, lp_not], dtype=np.float64)
            pair_losses.append(_jsd_from_logp_np(lq_der, lpb[:2]))
        elif spec.pair_kind == "subset_renorm":
            idx = list(spec.indices)
            sub_z = z[spec.idx_a, m[spec.idx_a]][idx]
            lq_proj = sub_z - float(np.logaddexp.reduce(sub_z))
            pair_losses.append(_jsd_from_logp_np(lq_proj, lpb[: len(idx)]))
        elif spec.pair_kind == "permutation_equivariant":
            if len(lpa) != len(lpb):
                raise ValueError(
                    f"permutation_equivariant length mismatch: {len(lpa)} vs {len(lpb)}"
                )
            pair_losses.append(_jsd_from_logp_np(lpa, lpb))
        elif spec.pair_kind == "partition_merge":
            lq_merged = np.array(
                [float(np.logaddexp.reduce(lpa[list(grp)])) for grp in spec.merge_groups],
                dtype=np.float64,
            )
            pair_losses.append(_jsd_from_logp_np(lq_merged, lpb[: len(spec.merge_groups)]))
        else:
            raise ValueError(f"Unsupported pair_kind: {spec.pair_kind!r}")

    pair_loss = float(np.mean(pair_losses)) if pair_losses else 0.0

    emd_losses: list[float] = []
    if target_logp is not None and is_score is not None:
        t_lp = np.asarray(target_logp, dtype=np.float64)
        sc = np.asarray(is_score, dtype=bool)
        for i in range(bsz):
            if not sc[i]:
                continue
            k = int(np.sum(m[i]))
            if k < 2:
                continue
            p = probs_list[i]
            active_t = t_lp[i, m[i]]
            ts = active_t - float(np.max(active_t))
            q = np.exp(ts)
            q = q / float(np.sum(q))
            cdf_p = np.cumsum(p)[:-1]
            cdf_q = np.cumsum(q)[:-1]
            emd_losses.append(float(np.mean((cdf_p - cdf_q) ** 2)))
    emd_loss = float(np.mean(emd_losses)) if emd_losses else 0.0
    return {"pair_loss": pair_loss, "emd_loss": emd_loss}


def compute_b2_coupled_loss_torch(
    full_last_logits: Any,
    code_token_ids: Any,
    mask: Any,
    *,
    teacher_logp_vocab: Any | None = None,
    has_teacher: Any | None = None,
    gold_indices: Any | None = None,
    coupled_pairs: Sequence[CoupledPairSpec] = (),
    is_score: Any | None = None,
    temperature: float = 2.0,
    alpha_ce: float = 0.5,
    valid_mass_weight: float = 0.05,
    lambda_pair: float = 0.25,
    lambda_emd: float = 0.15,
    teacher_wrong_ce_only: bool = False,
) -> dict[str, Any]:
    """Differentiable PyTorch b2-v1 loss: b1 (CE+KD+valid_mass) + log-space JSD + ordinal EMD.

    Computes both `marginal_event` and `subset_renorm` directly in log-probability space
    using `logsumexp` and Jensen-Shannon divergence (bounded in [0, ln 2], bounded logit
    gradients everywhere without division by small probabilities).
    """
    import torch

    b1 = compute_b1_distillation_loss_torch(
        full_last_logits,
        code_token_ids,
        mask,
        teacher_logp_vocab=teacher_logp_vocab,
        has_teacher=has_teacher,
        gold_indices=gold_indices,
        temperature=temperature,
        alpha_ce=alpha_ce,
        valid_mass_weight=valid_mass_weight,
        teacher_wrong_ce_only=teacher_wrong_ce_only,
    )

    logits_f32 = full_last_logits.float()
    device = logits_f32.device
    gathered_logits = logits_f32.gather(1, code_token_ids)
    neg_large = torch.tensor(-1e9, dtype=torch.float32, device=device)
    masked_z = torch.where(mask, gathered_logits, neg_large)
    log_p_1 = masked_z - torch.logsumexp(masked_z, dim=-1, keepdim=True)
    probs = torch.where(mask, torch.exp(log_p_1), torch.zeros_like(log_p_1))
    ln2 = math.log(2.0)

    def _jsd_logp_t(lp: Any, lq: Any) -> Any:
        lp_n = lp - torch.logsumexp(lp, dim=-1, keepdim=True)
        lq_n = lq - torch.logsumexp(lq, dim=-1, keepdim=True)
        lm = torch.logaddexp(lp_n, lq_n) - ln2
        p = torch.exp(lp_n)
        q = torch.exp(lq_n)
        # Clamp diff safely; p * (lp - lm) -> 0 smoothly as p -> 0
        t1 = p * (lp_n - lm).clamp(min=-80.0, max=ln2)
        t2 = q * (lq_n - lm).clamp(min=-80.0, max=ln2)
        return (0.5 * (t1.sum() + t2.sum())).clamp(min=0.0)

    pair_terms: list[Any] = []
    if lambda_pair > 0.0 and coupled_pairs:
        for spec in coupled_pairs:
            if spec.pair_kind == "marginal_event":
                ev_t = torch.tensor(spec.event_mask, dtype=torch.bool, device=device)
                k_a = len(spec.event_mask)
                lpa = log_p_1[spec.idx_a, :k_a]
                lp_ev = torch.logsumexp(lpa[ev_t], dim=-1)
                lp_not = torch.logsumexp(lpa[~ev_t], dim=-1)
                lq_der = torch.stack([lp_ev, lp_not])
                lpb = log_p_1[spec.idx_b, :2]
                pair_terms.append(_jsd_logp_t(lq_der, lpb))
            elif spec.pair_kind == "subset_renorm":
                idx_t = torch.tensor(spec.indices, dtype=torch.long, device=device)
                # Exact Luce conditioning in logit space: softmax(z_I) == renorm(softmax(z)[I])
                sub_z = gathered_logits[spec.idx_a].index_select(0, idx_t)
                lq_proj = sub_z - torch.logsumexp(sub_z, dim=-1, keepdim=True)
                lpb = log_p_1[spec.idx_b, : len(spec.indices)]
                pair_terms.append(_jsd_logp_t(lq_proj, lpb))
            elif spec.pair_kind == "permutation_equivariant":
                k_a = int(mask[spec.idx_a].sum().item())
                k_b = int(mask[spec.idx_b].sum().item())
                if k_a != k_b:
                    raise ValueError(f"permutation_equivariant K mismatch: {k_a} vs {k_b}")
                pair_terms.append(_jsd_logp_t(log_p_1[spec.idx_a, :k_a], log_p_1[spec.idx_b, :k_b]))
            elif spec.pair_kind == "partition_merge":
                k_a = int(mask[spec.idx_a].sum().item())
                lpa = log_p_1[spec.idx_a, :k_a]
                merged_lps = [
                    torch.logsumexp(
                        lpa.index_select(0, torch.tensor(grp, dtype=torch.long, device=device)),
                        dim=-1,
                    )
                    for grp in spec.merge_groups
                ]
                lq_merged = torch.stack(merged_lps)
                lpb = log_p_1[spec.idx_b, : len(spec.merge_groups)]
                pair_terms.append(_jsd_logp_t(lq_merged, lpb))
            else:
                raise ValueError(f"Unsupported pair_kind: {spec.pair_kind!r}")

    if pair_terms:
        pair_loss_mean = torch.stack(pair_terms).mean()
    else:
        pair_loss_mean = torch.tensor(0.0, dtype=torch.float32, device=device)

    emd_terms: list[Any] = []
    if lambda_emd > 0.0 and is_score is not None:
        bsz = logits_f32.shape[0]
        for i in range(bsz):
            if not bool(is_score[i].item()):
                continue
            k = int(mask[i].sum().item())
            if k < 2:
                continue
            p_i = probs[i, :k]
            q_i: Any | None = None
            if teacher_logp_vocab is not None and (
                has_teacher is None or bool(has_teacher[i].item())
            ):
                t_slice = teacher_logp_vocab[i, :k].float().detach()
                q_i = torch.softmax(t_slice, dim=-1)
            elif gold_indices is not None and int(gold_indices[i].item()) >= 0:
                q_i = torch.zeros(k, dtype=torch.float32, device=device)
                q_i[int(gold_indices[i].item())] = 1.0
            if q_i is not None:
                cdf_p = torch.cumsum(p_i, dim=-1)[:-1]
                cdf_q = torch.cumsum(q_i, dim=-1)[:-1]
                emd_terms.append(((cdf_p - cdf_q) ** 2).mean())

    if emd_terms:
        emd_loss_mean = torch.stack(emd_terms).mean()
    else:
        emd_loss_mean = torch.tensor(0.0, dtype=torch.float32, device=device)

    total_loss = b1["loss"] + float(lambda_pair) * pair_loss_mean + float(lambda_emd) * emd_loss_mean
    return {
        **b1,
        "loss": total_loss,
        "b1_loss_mean": b1["loss"].detach(),
        "pair_loss_mean": pair_loss_mean.detach(),
        "emd_loss_mean": emd_loss_mean.detach(),
    }
