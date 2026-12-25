"""Decision B1 distillation batching, Qwen3.5 LoRA module resolver, and PyTorch loss implementation."""

from __future__ import annotations

import importlib.util
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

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
    """One training example prepared for masked variable-K B1 distillation."""

    sample_id: str
    code_token_ids: list[int]
    teacher_logp_vocab: list[float] | None
    gold_index: int | None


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
    """Check whether fast Gated DeltaNet CUDA kernels (causal_conv1d, fla) are installed."""
    return {
        "causal_conv1d": importlib.util.find_spec("causal_conv1d") is not None,
        "fla": importlib.util.find_spec("fla") is not None,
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
