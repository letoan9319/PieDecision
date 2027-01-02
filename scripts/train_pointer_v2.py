"""Portable Colab L4 / CUDA two-phase trainer for PieDecision v2-Pointer.

Supports Full-FT (frozen base embed_tokens) and LoRA (r=64) with:
- Degenerate `score` permutation_equivariant deduplication (15,444 -> 15,090).
- Two-phase differential-LR training:
  - Phase 1: frozen backbone, train only PieDecisionPointerHead + 3 marker embeddings.
  - Phase 2: unfreeze non-embedding backbone (or LoRA adapters), differential LRs.
- Phase-aware checkpoint resume (`trainer_state.pt` + `latest_model/` + `best_model/`).
- Optional BF16 merged export (`--merge-bf16-dir`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TORCH_TPU_DEFER_AND_FUSE", "1")
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scripts.colab_train_student import (
    compute_resume_plan,
    load_samples_and_inline_teachers,
    load_teacher_parquet_dirs,
)

from piedecision.dataset_v1 import DEV_NOVEL_SCHEMA_FAMILIES
from piedecision.distill import (
    build_coupled_pair_specs,
    derive_partner_teacher_logp,
    verify_qwen35_kernels,
)
from piedecision.evaluate import PredictionRecord, compute_six_cell_nll, nll_for_record
from piedecision.pointer_loss import (
    PointerDistillBatchItem,
    build_pointer_padded_arrays,
    compute_pointer_b2_loss_torch,
)
from piedecision.pointer_model import PieDecisionPointerModel
from piedecision.pointer_prompts import (
    DEFAULT_POINTER_MAX_PROMPT_TOKENS,
    HYBRID_POINTER_PROMPT_VERSION,
    POINTER_PROMPT_VERSION,
    collate_pointer_batch,
    encode_pointer_prompt,
    render_pointer_prompt,
)
from piedecision.schema import DecisionSample
from piedecision.scoring import softmax_from_logp
from piedecision.tpu_utils import (
    DEFAULT_TPU_K_BUCKETS,
    DEFAULT_TPU_SEQ_BUCKETS,
    compute_tpu_static_batch_shape,
    detect_accelerator,
    empty_accelerator_cache,
    infer_runtime_kind,
    mark_step_if_xla,
    maybe_compile_for_accelerator,
    parse_int_buckets,
    seed_accelerator,
    state_dict_to_cpu,
    synchronize_accelerator,
)

_NO_DECAY_SUBSTRINGS = ("norm", "gate", "log_scale", "log_lm_scale", "layer_logits", "role_")


def filter_degenerate_pointer_samples(
    samples: Sequence[DecisionSample],
    *,
    prompt_version: str = POINTER_PROMPT_VERSION,
) -> tuple[list[DecisionSample], dict[str, int]]:
    """Drop `score` permutation_equivariant copies under `p2-v1` (kept under `p2-v2` where codes permute)."""
    if prompt_version == HYBRID_POINTER_PROMPT_VERSION:
        out = list(samples)
        return out, {"total_in": len(samples), "dropped_score_perm": 0, "total_out": len(out)}

    filtered: list[DecisionSample] = []
    dropped_score_perm = 0
    for sample in samples:
        b2m = (sample.metadata or {}).get("b2_pair")
        if (
            sample.question.type == "score"
            and isinstance(b2m, dict)
            and b2m.get("pair_kind") == "permutation_equivariant"
        ):
            dropped_score_perm += 1
            continue
        filtered.append(sample)
    stats = {
        "total_in": len(samples),
        "dropped_score_perm": dropped_score_perm,
        "total_out": len(filtered),
    }
    return filtered, stats


def _approx_sample_char_len(sample: DecisionSample) -> int:
    """Fast deterministic length proxy for length-bucketed micro-batching."""
    state_len = len(json.dumps(sample.state, ensure_ascii=False))
    instr_len = len(sample.question.instructions)
    if sample.question.type == "choice":
        opt_len = sum(len(o.description) for o in sample.question.options)
    elif sample.question.type == "score":
        opt_len = sum(len(lv.description) for lv in sample.question.levels)
    else:
        opt_len = 140
    return state_len + instr_len + opt_len


def plan_length_bucketed_paired_micro_batches(
    sample_ids: Sequence[str],
    pair_links: Sequence[tuple[str, str]],
    sample_lengths: Mapping[str, int],
    *,
    micro_batch_size: int,
    max_micro_batch_tokens: int = 0,
    seed: int = 17,
) -> list[list[str]]:
    """Group coupled pairs into length-bucketed micro-batches (cutting padding waste) then shuffle batches."""
    if micro_batch_size <= 0:
        raise ValueError(f"micro_batch_size must be > 0, got {micro_batch_size}")
    if not sample_ids:
        return []

    id_set = set(sample_ids)
    parent: dict[str, str] = {sid: sid for sid in sample_ids}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for a, b in pair_links:
        if a in id_set and b in id_set:
            _union(a, b)

    clusters_map: dict[str, list[str]] = {}
    for sid in sample_ids:
        clusters_map.setdefault(_find(sid), []).append(sid)

    rng = random.Random(seed)
    clusters = list(clusters_map.values())
    for cl in clusters:
        rng.shuffle(cl)

    def _cluster_sort_key(cl: list[str]) -> float:
        max_len = max(int(sample_lengths.get(sid, 1)) for sid in cl)
        return max_len * (1.0 + rng.uniform(-0.10, 0.10))

    clusters.sort(key=_cluster_sort_key)

    batches: list[list[str]] = []
    cur: list[str] = []
    cur_max_tok = 0
    for cl in clusters:
        cl_max_tok = max(int(sample_lengths.get(sid, 1)) for sid in cl)
        cand_len = len(cur) + len(cl)
        cand_max_tok = max(cur_max_tok, cl_max_tok)
        exceeds_size = cand_len > micro_batch_size
        exceeds_tokens = (
            max_micro_batch_tokens > 0 and cand_len * cand_max_tok > max_micro_batch_tokens
        )
        if cur and (exceeds_size or exceeds_tokens):
            batches.append(cur)
            cur = []
            cur_max_tok = 0
        if len(cl) >= micro_batch_size or (
            max_micro_batch_tokens > 0 and len(cl) * cl_max_tok >= max_micro_batch_tokens
        ):
            batches.append(cl)
        else:
            cur.extend(cl)
            cur_max_tok = max(cur_max_tok, cl_max_tok)
    if cur:
        batches.append(cur)

    rng.shuffle(batches)
    return batches


def compute_two_phase_schedule(
    total_steps: int,
    *,
    warmup_fraction: float = 0.10,
    warmup_steps_override: int = 0,
) -> dict[str, int]:
    """Compute Phase 1 (frozen-backbone warmup) and Phase 2 step counts."""
    total = max(1, int(total_steps))
    if warmup_steps_override > 0:
        phase1_steps = min(int(warmup_steps_override), total)
    else:
        phase1_steps = min(max(0, int(round(total * float(warmup_fraction)))), total)
    phase2_steps = max(0, total - phase1_steps)
    return {
        "phase1_steps": phase1_steps,
        "phase2_steps": phase2_steps,
        "total_steps": total,
    }


def _append_decay_split_groups(
    param_groups: list[dict[str, Any]],
    named_params: Sequence[tuple[str, Any]],
    *,
    lr: float,
    weight_decay: float,
) -> None:
    """Split trainable parameters into decay (2D+ weights) and no_decay (1D norms, biases, scalar gates)."""
    decay_params: list[Any] = []
    no_decay_params: list[Any] = []
    for name, param in named_params:
        if not param.requires_grad:
            continue
        lname = name.lower()
        is_no_decay = (
            param.ndim < 2
            or lname.endswith(".bias")
            or any(tok in lname for tok in _NO_DECAY_SUBSTRINGS)
        )
        if is_no_decay:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    if decay_params:
        param_groups.append({"params": decay_params, "lr": float(lr), "weight_decay": float(weight_decay)})
    if no_decay_params:
        param_groups.append({"params": no_decay_params, "lr": float(lr), "weight_decay": 0.0})


def build_pointer_optimizer_and_scheduler(
    model: PieDecisionPointerModel,
    *,
    phase: Literal[1, 2],
    lr_head: float,
    lr_backbone: float,
    weight_decay: float,
    total_phase_steps: int,
    warmup_ratio: float = 0.05,
    use_adam8bit: bool = False,
    lr_marker: float | None = None,
    lr_evidence: float | None = None,
    lr_norm: float | None = None,
) -> tuple[Any, Any]:
    """Build explicit role-based AdamW/AdamW8bit optimizer (with no_decay on gates/norms) and cosine scheduler.

    Guarantees (P0-01): every `requires_grad=True` parameter in `model` appears in `optimizer.param_groups`
    EXACTLY ONCE across explicit roles (`marker`, `head`, `evidence`, `backbone_norm`, `backbone_lora`,
    `backbone_layers`).
    """
    import torch
    from transformers import get_cosine_schedule_with_warmup

    if phase not in (1, 2):
        raise ValueError(f"Unsupported phase={phase!r}; expected 1 or 2")

    roles = model.get_parameter_groups_by_role()
    resolved_lr_marker = float(lr_head if lr_marker is None else lr_marker)
    resolved_lr_evidence = float(lr_head if lr_evidence is None else lr_evidence)
    resolved_lr_norm = float(lr_head if lr_norm is None else lr_norm)

    role_lrs: dict[str, float] = {
        "marker": resolved_lr_marker,
        "head": float(lr_head),
        "evidence": resolved_lr_evidence,
        "backbone_norm": resolved_lr_norm,
        "backbone_lora": float(lr_backbone),
        "backbone_layers": float(lr_backbone),
    }
    ordered_roles = (
        ("marker", "head", "evidence", "backbone_norm")
        if phase == 1
        else ("backbone_lora", "backbone_layers", "backbone_norm", "evidence", "marker", "head")
    )

    param_groups: list[dict[str, Any]] = []
    for role_name in ordered_roles:
        trainable_role = [(n, p) for n, p in roles[role_name] if p.requires_grad]
        if trainable_role:
            _append_decay_split_groups(
                param_groups,
                trainable_role,
                lr=role_lrs[role_name],
                weight_decay=weight_decay,
            )

    if not param_groups:
        raise ValueError(f"PieDecisionPointerModel has no trainable parameters in phase={phase}")

    # Strict P0-01 invariant: every trainable parameter must appear in optimizer exactly once.
    opt_param_ids = [id(p) for g in param_groups for p in g["params"]]
    model_req_ids = [id(p) for p in model.parameters() if p.requires_grad]
    if len(opt_param_ids) != len(set(opt_param_ids)):
        raise RuntimeError("Duplicate parameters detected across optimizer param_groups")
    if set(opt_param_ids) != set(model_req_ids):
        missing = len(set(model_req_ids) - set(opt_param_ids))
        extra = len(set(opt_param_ids) - set(model_req_ids))
        raise RuntimeError(
            f"Optimizer param coverage mismatch in phase={phase}: missing={missing}, extra={extra}"
        )

    opt_cls: Any = torch.optim.AdamW
    opt_kwargs: dict[str, Any] = {}
    all_cuda = torch.cuda.is_available() and all(
        p.is_cuda for g in param_groups for p in g["params"]
    )
    if use_adam8bit and all_cuda:
        try:
            import bitsandbytes as bnb

            opt_cls = bnb.optim.AdamW8bit
        except Exception:
            opt_cls = torch.optim.AdamW
    elif all_cuda:
        opt_kwargs["fused"] = True

    try:
        optimizer = opt_cls(param_groups, **opt_kwargs)
    except (RuntimeError, TypeError):
        optimizer = opt_cls(param_groups)
    steps = max(1, int(total_phase_steps))
    warmup_steps = max(1, int(steps * float(warmup_ratio))) if steps > 1 else 0
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, steps)
    return optimizer, scheduler


def _load_pointer_weights_inplace(model: PieDecisionPointerModel, checkpoint_dir: Path) -> None:
    """Reload saved pointer head, evidence blocks, backbone_norm, and backbone/adapter in place."""
    from safetensors.torch import load_file as safetensors_load_file

    head_path = checkpoint_dir / "pointer_head.safetensors"
    if head_path.is_file():
        head_state = safetensors_load_file(str(head_path))
        model.head.load_state_dict(head_state)

    ev_path = checkpoint_dir / "evidence_blocks.safetensors"
    if ev_path.is_file() and len(model.evidence_blocks) > 0:
        ev_state = safetensors_load_file(str(ev_path))
        model.evidence_blocks.load_state_dict(ev_state)

    backbone_dir = checkpoint_dir / "backbone"
    adapter_dir = checkpoint_dir / "adapter"
    if backbone_dir.is_dir():
        from transformers import AutoModel

        first_bb_param = next(model.backbone.parameters(), None)
        load_kwargs: dict[str, Any] = {}
        if first_bb_param is not None:
            load_kwargs["dtype"] = first_bb_param.dtype

        try:
            loaded_bb = AutoModel.from_pretrained(
                str(backbone_dir),
                use_kernels=False,
                **load_kwargs,
            )
        except TypeError:
            try:
                loaded_bb = AutoModel.from_pretrained(str(backbone_dir), **load_kwargs)
            except TypeError:
                loaded_bb = AutoModel.from_pretrained(str(backbone_dir))
        model.backbone.load_state_dict(loaded_bb.state_dict())
        del loaded_bb
    elif adapter_dir.is_dir():
        import torch
        from peft import set_peft_model_state_dict

        st_path = adapter_dir / "adapter_model.safetensors"
        if st_path.is_file():
            state_dict = safetensors_load_file(str(st_path))
        else:
            state_dict = torch.load(
                adapter_dir / "adapter_model.bin",
                map_location="cpu",
                weights_only=True,
            )
        set_peft_model_state_dict(model.backbone, state_dict)

    norm_path = checkpoint_dir / "backbone_norm.safetensors"
    norm_mod = model.get_final_norm()
    if norm_path.is_file() and norm_mod is not None:
        norm_raw = safetensors_load_file(str(norm_path))
        cur_state = norm_mod.state_dict()
        casted_norm = {
            k: v.to(device=cur_state[k].device, dtype=cur_state[k].dtype)
            for k, v in norm_raw.items()
            if k in cur_state
        }
        norm_mod.load_state_dict(casted_norm, strict=False)

    model.get_embed_tokens().weight.requires_grad_(False)


def _resolve_pad_token_id(tokenizer: Any) -> int:
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0)
    return int(pad_id) if pad_id is not None else 0


def run_pointer_training_loop(
    *,
    model: PieDecisionPointerModel,
    tokenizer: Any,
    train_samples: Sequence[DecisionSample],
    teacher_logp: Mapping[str, list[float]],
    dev_samples: Sequence[DecisionSample],
    output_dir: Path,
    extra_dev_samples: Sequence[DecisionSample] = (),
    merge_bf16_dir: Path | None = None,
    epochs: int = 2,
    micro_batch_size: int = 16,
    max_micro_batch_tokens: int = 0,
    grad_accum_steps: int = 4,
    eval_batch_size: int = 32,
    eval_every_steps: int = 100,
    phase1_fraction: float = 0.10,
    phase1_steps_override: int = 0,
    phase2_warmup_ratio: float = 0.10,
    lr_head_p1: float = 1e-3,
    lr_head_p2: float = 3e-4,
    lr_backbone: float = 1e-4,
    lr_marker: float | None = None,
    lr_evidence: float | None = None,
    lr_norm: float | None = None,
    weight_decay: float = 0.01,
    temperature: float = 2.0,
    alpha_ce: float = 0.5,
    lambda_brier: float = 0.25,
    lambda_pair: float = 0.35,
    lambda_pair_tv: float = 0.0,
    lambda_emd: float = 0.15,
    lambda_ptr_aux: float = 0.20,
    gate_wrong_teacher: bool = False,
    gold_label_smoothing: float = 0.0,
    mask_unsupervised_core: bool = True,
    detach_unsupervised_pair_anchor: bool = True,
    max_prompt_tokens: int = DEFAULT_POINTER_MAX_PROMPT_TOKENS,
    use_adam8bit: bool = False,
    resume: bool = False,
    seed: int = 17,
    max_steps_stop: int = 0,
    tpu_static_shapes: bool | None = None,
    tpu_seq_buckets: Sequence[int] = DEFAULT_TPU_SEQ_BUCKETS,
    tpu_k_buckets: Sequence[int] = DEFAULT_TPU_K_BUCKETS,
    compile_model: bool = False,
) -> dict[str, Any]:
    """Run two-phase differential-LR v2-Pointer training with phase-aware checkpoint resume."""
    import torch

    t0 = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pad_id = _resolve_pad_token_id(tokenizer)
    device = next(model.backbone.parameters()).device
    runtime_kind = infer_runtime_kind(device)
    is_tpu = runtime_kind in ("torch_tpu", "torch_xla")
    use_static_shapes = is_tpu if tpu_static_shapes is None else bool(tpu_static_shapes)
    seq_buckets_t = tuple(int(x) for x in tpu_seq_buckets)
    k_buckets_t = tuple(int(x) for x in tpu_k_buckets)
    seed_accelerator(seed, device)
    forward_model: Any = (
        maybe_compile_for_accelerator(model, device) if compile_model else model
    )
    prompt_version = str(getattr(model.config, "prompt_version", POINTER_PROMPT_VERSION))

    filtered_samples, filter_stats = filter_degenerate_pointer_samples(
        train_samples, prompt_version=prompt_version
    )
    print(
        f"[train_pointer_v2] prompt_version={prompt_version} filter_degenerate_pointer_samples: "
        f"{filter_stats['total_in']} -> {filter_stats['total_out']} "
        f"(dropped_score_perm={filter_stats['dropped_score_perm']})",
        flush=True,
    )

    teachers: dict[str, list[float]] = {k: list(v) for k, v in teacher_logp.items()}
    for s in filtered_samples:
        meta = s.metadata or {}
        b2m_chk = meta.get("b2_pair")
        if meta.get("teacher_dropped") or (isinstance(b2m_chk, dict) and b2m_chk.get("probe_only")):
            teachers.pop(s.sample_id, None)

    pair_links: list[tuple[str, str]] = []
    derived_partners = 0
    for s in filtered_samples:
        meta = s.metadata or {}
        b2m = meta.get("b2_pair")
        if not isinstance(b2m, dict):
            continue
        base_id = str(b2m["base_sample_id"])
        pair_links.append((base_id, s.sample_id))
        if meta.get("teacher_dropped") or b2m.get("probe_only"):
            continue
        if s.sample_id not in teachers and base_id in teachers:
            pk = str(b2m["pair_kind"])
            if pk == "monotonic_geq":
                continue
            derived = derive_partner_teacher_logp(
                teachers[base_id],
                pair_kind=b2m["pair_kind"],
                event_mask=b2m.get("event_mask"),
                keep_indices=b2m.get("keep_indices"),
                merge_groups=b2m.get("merge_groups"),
                extended_k=(
                    len(s.question.canonical_option_ids())
                    if pk == "irrelevant_option"
                    else None
                ),
            )
            teachers[s.sample_id] = [float(x) for x in derived.tolist()]
            derived_partners += 1

    print(
        f"[train_pointer_v2] train={len(filtered_samples)} teachers={len(teachers)} "
        f"pairs={len(pair_links)} derived_partners={derived_partners} "
        f"dev={len(dev_samples)} extra_dev={len(extra_dev_samples)}",
        flush=True,
    )

    def _encode_sample(sample: DecisionSample, *, perm: int, shuffle_opts: bool) -> Any:
        custom_noul = (sample.metadata or {}).get("noul_descriptions")
        noul_descs = (
            custom_noul
            if isinstance(custom_noul, dict) and "true" in custom_noul and "false" in custom_noul
            else None
        )
        pp = render_pointer_prompt(
            sample.state,
            sample.question,
            permutation=perm,
            seed=seed,
            sample_id=sample.sample_id,
            shuffle_options=shuffle_opts,
            noul_descriptions=noul_descs,
            prompt_version=prompt_version,
        )
        return encode_pointer_prompt(
            pp,
            tokenizer=tokenizer,
            max_prompt_tokens=max_prompt_tokens,
            truncate_state=True,
        )

    ev_chunk_size: int | None = (
        int(model.config.evidence_chunk_size) if len(model.evidence_blocks) > 0 else None
    )

    def _build_forward_kwargs(collated: Mapping[str, np.ndarray]) -> dict[str, Any]:
        kw: dict[str, Any] = {}
        if "option_code_indices" in collated:
            kw["option_code_indices"] = torch.tensor(
                collated["option_code_indices"], dtype=torch.long, device=device
            )
        if "has_lm_anchor" in collated:
            kw["has_lm_anchor"] = torch.tensor(
                collated["has_lm_anchor"], dtype=torch.bool, device=device
            )
        if "state_spans" in collated:
            kw["state_spans"] = torch.tensor(
                collated["state_spans"], dtype=torch.long, device=device
            )
        if "state_num_chunks" in collated:
            kw["state_num_chunks"] = int(collated["state_num_chunks"])
        return kw

    cached_dev = [(s, _encode_sample(s, perm=0, shuffle_opts=True)) for s in dev_samples]
    dev_order = sorted(range(len(cached_dev)), key=lambda i: len(cached_dev[i][1].input_ids))
    cached_ext = [(s, _encode_sample(s, perm=0, shuffle_opts=True)) for s in extra_dev_samples]
    ext_order = sorted(range(len(cached_ext)), key=lambda i: len(cached_ext[i][1].input_ids))

    def _score_cached(
        cached: list[tuple[DecisionSample, Any]],
        order_idxs: list[int],
    ) -> tuple[list[PredictionRecord], list[dict[str, Any]]]:
        model.eval()
        recs: list[PredictionRecord | None] = [None] * len(cached)
        rows: list[dict[str, Any] | None] = [None] * len(cached)
        with torch.inference_mode():
            for st in range(0, len(order_idxs), eval_batch_size):
                idxs = order_idxs[st : st + eval_batch_size]
                chunk = [cached[i] for i in idxs]
                exs = [ex for _, ex in chunk]
                if use_static_shapes:
                    s_b, s_t, s_k = compute_tpu_static_batch_shape(
                        [len(ex.input_ids) for ex in exs],
                        [len(ex.opt_end_positions) for ex in exs],
                        seq_buckets=seq_buckets_t,
                        k_buckets=k_buckets_t,
                        target_batch_size=eval_batch_size,
                        max_batch_tokens=max_micro_batch_tokens,
                    )
                    collated = collate_pointer_batch(
                        exs,
                        pad_token_id=pad_id,
                        pad_to_seq_len=s_t,
                        pad_to_max_k=s_k,
                        pad_to_batch_size=s_b,
                        evidence_chunk_size=ev_chunk_size,
                    )
                else:
                    collated = collate_pointer_batch(
                        exs,
                        pad_token_id=pad_id,
                        evidence_chunk_size=ev_chunk_size,
                    )
                logits = forward_model(
                    input_ids=torch.tensor(collated["input_ids"], dtype=torch.long, device=device),
                    attention_mask=torch.tensor(collated["attention_mask"], dtype=torch.long, device=device),
                    marker_types=torch.tensor(collated["marker_types"], dtype=torch.long, device=device),
                    opt_end_positions=torch.tensor(collated["opt_end_positions"], dtype=torch.long, device=device),
                    option_mask=torch.tensor(collated["option_mask"], dtype=torch.bool, device=device),
                    decide_positions=torch.tensor(collated["decide_positions"], dtype=torch.long, device=device),
                    **_build_forward_kwargs(collated),
                ).float()
                real_logits_cpu = logits[: len(chunk)].detach().cpu()
                for r_i, (orig_i, (s, ex)) in enumerate(zip(idxs, chunk, strict=True)):
                    k = len(ex.canonical_option_ids)
                    row_z = real_logits_cpu[r_i, :k]
                    ell = (row_z - torch.logsumexp(row_z, dim=-1)).numpy()
                    probs = softmax_from_logp(ell, 1.0)
                    lvals = (
                        [float(lv.value) for lv in s.question.levels]
                        if s.question.type == "score"
                        else None
                    )
                    recs[orig_i] = PredictionRecord(
                        sample_id=s.sample_id,
                        group_id=s.group_id,
                        schema_family=s.schema_family,
                        kind=s.question.type,
                        state_lang=s.state_lang,
                        option_ids=ex.canonical_option_ids,
                        probs=probs,
                        logp_canonical=ell,
                        gold_id=str(s.gold_id),
                        level_values=lvals,
                        valid_mass=1.0,
                    )
                    rows[orig_i] = {
                        "sample_id": s.sample_id,
                        "group_id": s.group_id,
                        "schema_family": s.schema_family,
                        "is_novel": s.schema_family in DEV_NOVEL_SCHEMA_FAMILIES,
                        "kind": s.question.type,
                        "state_lang": s.state_lang,
                        "option_ids": ex.canonical_option_ids,
                        "probs": [float(x) for x in probs.tolist()],
                        "logp_canonical": [float(x) for x in ell.tolist()],
                        "gold_id": str(s.gold_id),
                        "level_values": lvals,
                        "valid_mass": 1.0,
                    }
        return [r for r in recs if r is not None], [r for r in rows if r is not None]

    def evaluate_all() -> tuple[dict[str, Any], dict[str, Any] | None, list[dict[str, Any]]]:
        final_recs, final_rows = _score_cached(cached_dev, dev_order)
        ev_all = compute_six_cell_nll(final_recs)
        nov_recs = [r for r in final_recs if r.schema_family in DEV_NOVEL_SCHEMA_FAMILIES]
        ev_nov = compute_six_cell_nll(nov_recs) if nov_recs else None
        dev_m = {
            "six_cell_nll": round(ev_all.six_cell_nll, 4),
            "novel_nll": round(ev_nov.six_cell_nll, 4) if ev_nov is not None else None,
            "choice_acc": round(ev_all.choice_accuracy or 0.0, 4),
            "noul_brier": round(ev_all.noul_brier or 0.0, 4),
            "score_mae": round(ev_all.score_mae or 0.0, 4),
        }
        ext_m: dict[str, Any] | None = None
        if cached_ext:
            ext_recs, _ = _score_cached(cached_ext, ext_order)
            nlls = [nll_for_record(r) for r in ext_recs]
            sc_recs = [r for r in ext_recs if r.kind == "score"]
            ext_m = {
                "n": len(ext_recs),
                "mean_nll": round(float(np.mean(nlls)), 5),
                "acc": round(
                    float(
                        np.mean(
                            [
                                1.0 if r.option_ids[int(np.argmax(r.probs))] == r.gold_id else 0.0
                                for r in ext_recs
                            ]
                        )
                    ),
                    4,
                ),
                "score_acc": round(
                    float(
                        np.mean(
                            [
                                1.0 if r.option_ids[int(np.argmax(r.probs))] == r.gold_id else 0.0
                                for r in sc_recs
                            ]
                        )
                    ),
                    4,
                )
                if sc_recs
                else None,
            }
        return dev_m, ext_m, final_rows

    sample_est_tokens = {
        s.sample_id: max(1, math.ceil(_approx_sample_char_len(s) / 3.0) + 64)
        for s in filtered_samples
    }
    est_mbs = len(
        plan_length_bucketed_paired_micro_batches(
            [s.sample_id for s in filtered_samples],
            pair_links,
            sample_est_tokens,
            micro_batch_size=micro_batch_size,
            max_micro_batch_tokens=max_micro_batch_tokens,
            seed=seed,
        )
    )
    steps_per_ep = max(1, math.ceil(est_mbs / grad_accum_steps))
    total_steps = steps_per_ep * epochs
    two_phase = compute_two_phase_schedule(
        total_steps,
        warmup_fraction=phase1_fraction,
        warmup_steps_override=phase1_steps_override,
    )
    phase1_steps = two_phase["phase1_steps"]
    phase2_steps = two_phase["phase2_steps"]

    def _activate_phase(target_phase: Literal[1, 2]) -> tuple[Any, Any]:
        model.configure_phase_trainability(target_phase)
        if target_phase == 1:
            return build_pointer_optimizer_and_scheduler(
                model,
                phase=1,
                lr_head=lr_head_p1,
                lr_backbone=lr_backbone,
                lr_marker=lr_marker,
                lr_evidence=lr_evidence,
                lr_norm=lr_norm,
                weight_decay=weight_decay,
                total_phase_steps=max(1, phase1_steps),
                use_adam8bit=use_adam8bit,
            )
        return build_pointer_optimizer_and_scheduler(
            model,
            phase=2,
            lr_head=lr_head_p2,
            lr_backbone=lr_backbone,
            lr_marker=lr_marker,
            lr_evidence=lr_evidence,
            lr_norm=lr_norm,
            weight_decay=weight_decay,
            total_phase_steps=max(1, phase2_steps),
            warmup_ratio=phase2_warmup_ratio,
            use_adam8bit=use_adam8bit,
        )

    start_epoch = 0
    skip_mbs_in_start_epoch = 0
    already_finished = False
    global_step = 0
    best_nll = float("inf")
    history: list[dict[str, Any]] = []
    current_phase: Literal[1, 2] = 1 if phase1_steps > 0 else 2
    ckpt_path = out_dir / "trainer_state.pt"

    if resume and ckpt_path.is_file():
        st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        global_step = int(st["global_step"])
        best_nll = float(st["best_nll"])
        if isinstance(st.get("history"), list):
            history = list(st["history"])
        plan_res = compute_resume_plan(
            st,
            epochs=epochs,
            total_steps=total_steps,
            steps_per_epoch=steps_per_ep,
        )
        already_finished = bool(plan_res["already_finished"])
        start_epoch = int(plan_res["start_epoch"])
        skip_mbs_in_start_epoch = int(plan_res["skip_mbs_in_start_epoch"])

        latest_dir = out_dir / "latest_model"
        if latest_dir.is_dir():
            _load_pointer_weights_inplace(model, latest_dir)

        saved_phase = int(st.get("phase", 1 if global_step < phase1_steps else 2))
        current_phase = 2 if (phase1_steps == 0 or global_step >= phase1_steps) else 1
        optimizer, scheduler = _activate_phase(current_phase)
        if saved_phase == current_phase:
            optimizer.load_state_dict(st["optimizer"])
            scheduler.load_state_dict(st["scheduler"])
        print(
            f"[train_pointer_v2] Resumed step={global_step}/{total_steps} phase={current_phase} "
            f"(saved_phase={saved_phase}) best_nll={best_nll:.5f} "
            f"start_epoch={start_epoch} skip_mbs={skip_mbs_in_start_epoch} finished={already_finished}",
            flush=True,
        )
    else:
        optimizer, scheduler = _activate_phase(current_phase)

    sample_by_id = {s.sample_id: s for s in filtered_samples}
    stopped_early = False
    total_params = sum(p.numel() for p in model.parameters())
    trainable_param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    est_total_tokens = int(sum(sample_est_tokens.values()) * epochs)
    target_end_step = min(total_steps, max_steps_stop) if max_steps_stop > 0 else total_steps
    print(
        f"[train_pointer_v2] plan: total_steps={total_steps} (stop_at={target_end_step}) "
        f"steps_per_ep={steps_per_ep} p1={phase1_steps} p2={phase2_steps} "
        f"est_tokens={est_total_tokens:,} total_params={total_params:,} "
        f"trainable_p{current_phase}={trainable_param_count:,} ({100.0 * trainable_param_count / max(total_params, 1):.2f}%)",
        flush=True,
    )
    is_cuda_dev = bool(torch.cuda.is_available() and getattr(device, "type", "") == "cuda")
    if is_cuda_dev:
        torch.cuda.reset_peak_memory_stats(device)
    t_loop_start = time.perf_counter()
    session_steps_done = 0
    total_tokens_processed = 0

    def _fmt_dur(seconds: float) -> str:
        s_val = max(0.0, float(seconds))
        if s_val < 120.0:
            return f"{s_val:.0f}s"
        if s_val < 7200.0:
            return f"{s_val / 60.0:.1f}m"
        return f"{s_val / 3600.0:.2f}h"

    for epoch in range(start_epoch, epochs):
        if already_finished or global_step >= total_steps or stopped_early:
            break
        model.train()
        mb_ids = plan_length_bucketed_paired_micro_batches(
            [s.sample_id for s in filtered_samples],
            pair_links,
            sample_est_tokens,
            micro_batch_size=micro_batch_size,
            max_micro_batch_tokens=max_micro_batch_tokens,
            seed=seed + epoch,
        )
        epoch_batches = [[sample_by_id[sid] for sid in b] for b in mb_ids]

        optimizer.zero_grad(set_to_none=True)
        total_mbs = len(epoch_batches)
        skip_mbs = skip_mbs_in_start_epoch if epoch == start_epoch else 0
        win_loss_t = torch.zeros((), dtype=torch.float32, device=device)
        win_kd_t = torch.zeros((), dtype=torch.float32, device=device)
        win_ce_t = torch.zeros((), dtype=torch.float32, device=device)
        win_brier_t = torch.zeros((), dtype=torch.float32, device=device)
        win_pair_t = torch.zeros((), dtype=torch.float32, device=device)
        win_emd_t = torch.zeros((), dtype=torch.float32, device=device)
        win_aux_t = torch.zeros((), dtype=torch.float32, device=device)
        win_pairs = win_mbs_cnt = 0

        for mb_pos, chunk in enumerate(epoch_batches):
            if mb_pos < skip_mbs:
                continue
            if global_step >= total_steps or stopped_early:
                break
            win_start = (mb_pos // grad_accum_steps) * grad_accum_steps
            win_mbs = min(grad_accum_steps, total_mbs - win_start)

            encoded_examples: list[Any] = []
            d_items: list[PointerDistillBatchItem] = []
            pos_in_mb: dict[str, int] = {}

            for local_i, s in enumerate(chunk):
                pos_in_mb[s.sample_id] = local_i
                b2m = (s.metadata or {}).get("b2_pair")
                perm_off = (
                    int(b2m.get("permutation_offset", 1))
                    if isinstance(b2m, dict) and b2m.get("pair_kind") == "permutation_equivariant"
                    else 0
                )
                ex = _encode_sample(s, perm=epoch + perm_off, shuffle_opts=True)
                encoded_examples.append(ex)
                is_probe_only = isinstance(b2m, dict) and bool(b2m.get("probe_only"))
                gold_idx = (
                    None
                    if is_probe_only
                    else (ex.canonical_option_ids.index(s.gold_id) if s.gold_id else None)
                )
                d_items.append(
                    PointerDistillBatchItem(
                        sample_id=s.sample_id,
                        k=len(ex.canonical_option_ids),
                        teacher_logp_vocab=None if is_probe_only else teachers.get(s.sample_id),
                        gold_index=gold_idx,
                        is_score=(s.question.type == "score"),
                    )
                )

            coupled_specs = build_coupled_pair_specs(chunk, pos_in_mb)
            if use_static_shapes:
                s_b, s_t, s_k = compute_tpu_static_batch_shape(
                    [len(ex.input_ids) for ex in encoded_examples],
                    [len(ex.opt_end_positions) for ex in encoded_examples],
                    seq_buckets=seq_buckets_t,
                    k_buckets=k_buckets_t,
                    target_batch_size=micro_batch_size,
                    max_batch_tokens=max_micro_batch_tokens,
                )
                collated = collate_pointer_batch(
                    encoded_examples,
                    pad_token_id=pad_id,
                    pad_to_seq_len=s_t,
                    pad_to_max_k=s_k,
                    pad_to_batch_size=s_b,
                    evidence_chunk_size=ev_chunk_size,
                )
                arrs = build_pointer_padded_arrays(
                    d_items,
                    max_k=s_k,
                    pad_to_batch_size=s_b,
                )
                row_mask_t: Any = torch.tensor(arrs["row_mask"], dtype=torch.bool, device=device)
            else:
                collated = collate_pointer_batch(
                    encoded_examples,
                    pad_token_id=pad_id,
                    evidence_chunk_size=ev_chunk_size,
                )
                arrs = build_pointer_padded_arrays(d_items, max_k=collated["option_mask"].shape[1])
                row_mask_t = None

            total_tokens_processed += int(np.sum(collated["attention_mask"]))

            mask_t = torch.tensor(arrs["mask"], dtype=torch.bool, device=device)
            teacher_t = torch.tensor(arrs["teacher_logp_vocab"], dtype=torch.float32, device=device)
            has_teacher_t = torch.tensor(arrs["has_teacher"], dtype=torch.bool, device=device)
            gold_t = torch.tensor(arrs["gold_indices"], dtype=torch.long, device=device)
            is_score_t = torch.tensor(arrs["is_score"], dtype=torch.bool, device=device)

            use_ptr_aux = bool(model.config.use_lm_anchor and lambda_ptr_aux > 0.0)
            fwd_out = forward_model(
                input_ids=torch.tensor(collated["input_ids"], dtype=torch.long, device=device),
                attention_mask=torch.tensor(collated["attention_mask"], dtype=torch.long, device=device),
                marker_types=torch.tensor(collated["marker_types"], dtype=torch.long, device=device),
                opt_end_positions=torch.tensor(collated["opt_end_positions"], dtype=torch.long, device=device),
                option_mask=torch.tensor(collated["option_mask"], dtype=torch.bool, device=device),
                decide_positions=torch.tensor(collated["decide_positions"], dtype=torch.long, device=device),
                return_components=use_ptr_aux,
                **_build_forward_kwargs(collated),
            )
            if use_ptr_aux:
                pointer_logits, ptr_only_logits, _ = fwd_out
            else:
                pointer_logits = fwd_out
                ptr_only_logits = None

            loss_dict = compute_pointer_b2_loss_torch(
                pointer_logits,
                mask_t,
                teacher_logp_vocab=teacher_t,
                has_teacher=has_teacher_t,
                gold_indices=gold_t,
                coupled_pairs=coupled_specs,
                is_score=is_score_t,
                temperature=temperature,
                alpha_ce=alpha_ce,
                lambda_brier=lambda_brier,
                lambda_pair=lambda_pair,
                lambda_pair_tv=lambda_pair_tv,
                lambda_emd=lambda_emd,
                gate_wrong_teacher=gate_wrong_teacher,
                gold_label_smoothing=gold_label_smoothing,
                row_mask=row_mask_t,
                mask_unsupervised_core=mask_unsupervised_core,
                detach_unsupervised_pair_anchor=detach_unsupervised_pair_anchor,
            )
            total_mb_loss = loss_dict["loss"]
            if use_ptr_aux and ptr_only_logits is not None:
                aux_dict = compute_pointer_b2_loss_torch(
                    ptr_only_logits,
                    mask_t,
                    teacher_logp_vocab=teacher_t,
                    has_teacher=has_teacher_t,
                    gold_indices=gold_t,
                    coupled_pairs=(),
                    is_score=None,
                    temperature=temperature,
                    alpha_ce=alpha_ce,
                    lambda_brier=lambda_brier,
                    lambda_pair=0.0,
                    lambda_pair_tv=0.0,
                    lambda_emd=0.0,
                    gate_wrong_teacher=gate_wrong_teacher,
                    gold_label_smoothing=gold_label_smoothing,
                    row_mask=row_mask_t,
                    mask_unsupervised_core=mask_unsupervised_core,
                )
                total_mb_loss = total_mb_loss + float(lambda_ptr_aux) * aux_dict["loss"]
                win_aux_t = win_aux_t + aux_dict["loss"].detach()
                del aux_dict

            (total_mb_loss / win_mbs).backward()
            win_loss_t = win_loss_t + total_mb_loss.detach()
            win_kd_t = win_kd_t + loss_dict["kd_mean"].detach()
            win_ce_t = win_ce_t + loss_dict["ce_mean"].detach()
            win_brier_t = win_brier_t + loss_dict["brier_mean"].detach()
            win_pair_t = win_pair_t + loss_dict["pair_loss_mean"].detach()
            win_emd_t = win_emd_t + loss_dict["emd_loss_mean"].detach()
            win_pairs += len(coupled_specs)
            win_mbs_cnt += 1
            del fwd_out, pointer_logits, ptr_only_logits, loss_dict, total_mb_loss
            mark_step_if_xla(device)

            mb_idx = mb_pos + 1
            if (mb_idx % grad_accum_steps == 0) or (mb_idx == total_mbs):
                trainable_params = [p for p in model.parameters() if p.requires_grad]
                gnorm_t = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                mark_step_if_xla(device)
                global_step += 1
                session_steps_done += 1

                hit_stop = max_steps_stop > 0 and global_step >= max_steps_stop
                should_log = (global_step in (1, 5, 20, 50) or global_step % 25 == 0 or hit_stop)
                should_eval = (
                    (eval_every_steps > 0 and global_step % eval_every_steps == 0)
                    or (mb_idx == total_mbs)
                    or hit_stop
                )

                d = max(1, win_mbs_cnt)
                s_pairs = win_pairs
                if should_log or should_eval or not is_tpu:
                    metrics_vec = torch.stack(
                        [
                            win_loss_t,
                            win_kd_t,
                            win_ce_t,
                            win_brier_t,
                            win_pair_t,
                            win_emd_t,
                            win_aux_t,
                            gnorm_t.detach().float()
                            if isinstance(gnorm_t, torch.Tensor)
                            else torch.tensor(float(gnorm_t), dtype=torch.float32, device=device),
                        ]
                    ).cpu().tolist()
                    s_loss = float(metrics_vec[0]) / d
                    s_kd = float(metrics_vec[1]) / d
                    s_ce = float(metrics_vec[2]) / d
                    s_brier = float(metrics_vec[3]) / d
                    s_pair = float(metrics_vec[4]) / d
                    s_emd = float(metrics_vec[5]) / d
                    s_aux = float(metrics_vec[6]) / d
                    gnorm = float(metrics_vec[7])
                    if not math.isfinite(s_loss) or not math.isfinite(gnorm):
                        raise RuntimeError(
                            f"Non-finite loss/grad_norm (loss={s_loss}, gnorm={gnorm}) at "
                            f"phase={current_phase} epoch={epoch} step={global_step}"
                        )
                else:
                    s_loss = s_kd = s_ce = s_brier = s_pair = s_emd = s_aux = gnorm = 0.0

                win_loss_t.zero_()
                win_kd_t.zero_()
                win_ce_t.zero_()
                win_brier_t.zero_()
                win_pair_t.zero_()
                win_emd_t.zero_()
                win_aux_t.zero_()
                win_pairs = win_mbs_cnt = 0

                if should_log:
                    loop_elapsed_s = max(time.perf_counter() - t_loop_start, 1e-6)
                    sec_per_step = loop_elapsed_s / max(session_steps_done, 1)
                    rem_steps = max(0, target_end_step - global_step)
                    eta_s = rem_steps * sec_per_step
                    tok_per_s = total_tokens_processed / loop_elapsed_s
                    cur_lr = float(optimizer.param_groups[0]["lr"])
                    pct_done = 100.0 * global_step / max(target_end_step, 1)
                    vram_part = ""
                    if is_cuda_dev:
                        v_alloc = torch.cuda.max_memory_allocated(device) / (1024**3)
                        v_res = torch.cuda.max_memory_reserved(device) / (1024**3)
                        vram_part = f" | vram={v_alloc:.1f}/{v_res:.1f}GB"
                    print(
                        f"[p{current_phase} step {global_step}/{target_end_step} ({pct_done:4.1f}%)] "
                        f"loss={s_loss:.4f} kd={s_kd:.4f} ce={s_ce:.4f} brier={s_brier:.4f} "
                        f"pair={s_pair:.4f} (n={s_pairs}) emd={s_emd:.4f} aux={s_aux:.4f} gnorm={gnorm:.3f} "
                        f"| lr={cur_lr:.2e} | {sec_per_step:.2f}s/step | {tok_per_s:.0f} tok/s "
                        f"| elapsed={_fmt_dur(loop_elapsed_s)} | ETA={_fmt_dur(eta_s)}{vram_part}",
                        flush=True,
                    )

                if should_eval:
                    dev_m, ext_m, pred_rows = evaluate_all()
                    model.train()
                    sel_nll = (
                        0.5 * float(dev_m["six_cell_nll"]) + 0.5 * float(ext_m["mean_nll"])
                        if ext_m is not None
                        else float(dev_m["six_cell_nll"])
                    )
                    rec = {
                        "phase": current_phase,
                        "epoch": epoch,
                        "step": global_step,
                        "loss": round(s_loss, 4),
                        "brier_loss": round(s_brier, 4),
                        "pair_loss": round(s_pair, 4),
                        "emd_loss": round(s_emd, 4),
                        "selection_nll": round(sel_nll, 5),
                        "dev": dev_m,
                        "dev_ext": ext_m,
                        "head_diagnostics": model.head.get_diagnostics(),
                        "evidence_diagnostics": model.get_evidence_diagnostics(),
                    }
                    history.append(rec)
                    print(f"[eval p{current_phase} step {global_step}/{total_steps}] {json.dumps(rec)}", flush=True)
                    synchronize_accelerator(device)
                    model.save_pretrained(out_dir / "latest_model", tokenizer=tokenizer)
                    if sel_nll < best_nll:
                        best_nll = sel_nll
                        model.save_pretrained(out_dir / "best_model", tokenizer=tokenizer)
                        with (out_dir / "best_dev_predictions.jsonl").open("w", encoding="utf-8") as fh:
                            for row in pred_rows:
                                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    torch.save(
                        {
                            "phase": current_phase,
                            "epoch": epoch,
                            "global_step": global_step,
                            "total_steps": total_steps,
                            "completed_mbs_in_epoch": mb_idx,
                            "epoch_finished": mb_idx >= total_mbs,
                            "best_nll": best_nll,
                            "history": history,
                            "optimizer": state_dict_to_cpu(optimizer.state_dict()),
                            "scheduler": scheduler.state_dict(),
                        },
                        ckpt_path,
                    )
                    empty_accelerator_cache(device)

                if hit_stop:
                    stopped_early = True
                    break

                if current_phase == 1 and global_step >= phase1_steps and global_step < total_steps:
                    current_phase = 2
                    del optimizer, scheduler
                    empty_accelerator_cache(device)
                    optimizer, scheduler = _activate_phase(2)
                    trainable_param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
                    print(
                        f"[train_pointer_v2] Transitioned to Phase 2 at step={global_step}/{total_steps} "
                        f"(lr_backbone={lr_backbone}, lr_head={lr_head_p2}, "
                        f"trainable_p2={trainable_param_count:,} [{100.0 * trainable_param_count / max(total_params, 1):.2f}%])",
                        flush=True,
                    )

    merged_exported = False
    if merge_bf16_dir is not None and not stopped_early:
        src_dir = out_dir / "best_model" if (out_dir / "best_model").is_dir() else out_dir / "latest_model"
        if src_dir.is_dir():
            _load_pointer_weights_inplace(model, src_dir)
        model.save_pretrained(Path(merge_bf16_dir), tokenizer=tokenizer, merge_lora=True)
        merged_exported = True

    elapsed_total_s = max(time.perf_counter() - t0, 1e-6)
    loop_total_s = max(time.perf_counter() - t_loop_start, 1e-6)
    peak_vram_alloc_gb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if is_cuda_dev else 0.0
    )
    peak_vram_res_gb = (
        round(torch.cuda.max_memory_reserved(device) / (1024**3), 3) if is_cuda_dev else 0.0
    )

    summary = {
        "architecture": model.config.architecture,
        "model_version": model.config.model_version,
        "accelerator_kind": runtime_kind,
        "tpu_static_shapes": use_static_shapes,
        "prompt_version": model.config.prompt_version,
        "use_lm_anchor": model.config.use_lm_anchor,
        "bidirectional_full_attention": model.config.bidirectional_full_attention,
        "base_model": model.config.base_model,
        "train_mode": model.config.train_mode,
        "original_num_hidden_layers": model.config.original_num_hidden_layers,
        "keep_num_layers": model.config.keep_num_layers,
        "total_params": int(total_params),
        "trainable_params": int(trainable_param_count),
        "total_tokens_processed": int(total_tokens_processed),
        "avg_tokens_per_sec": round(total_tokens_processed / loop_total_s, 1),
        "peak_vram_allocated_gb": peak_vram_alloc_gb,
        "peak_vram_reserved_gb": peak_vram_res_gb,
        "evidence_layer_indices": list(model.config.evidence_layer_indices),
        "evidence_chunk_size": model.config.evidence_chunk_size,
        "layer_fusion_indices": list(model.config.layer_fusion_indices),
        "cross_option_layers": model.config.cross_option_layers,
        "head_diagnostics": model.head.get_diagnostics(),
        "evidence_diagnostics": model.get_evidence_diagnostics(),
        "filter_stats": filter_stats,
        "gate_wrong_teacher": bool(gate_wrong_teacher),
        "gold_label_smoothing": float(gold_label_smoothing),
        "lambda_pair": float(lambda_pair),
        "lambda_pair_tv": float(lambda_pair_tv),
        "detach_unsupervised_pair_anchor": bool(detach_unsupervised_pair_anchor),
        "two_phase_schedule": two_phase,
        "current_phase": current_phase,
        "best_selection_nll": best_nll,
        "global_steps": global_step,
        "total_steps": total_steps,
        "stopped_early": stopped_early,
        "merged_exported": merged_exported,
        "elapsed_seconds": round(elapsed_total_s, 1),
        "history": history,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Portable Colab L4 / CUDA / TPU two-phase trainer for PieDecision v2-Pointer")
    p.add_argument("--base-model", default="Qwen/Qwen3.5-2B", help="Base HF model ID (e.g. Qwen/Qwen3.5-2B, Qwen/Qwen3.5-0.8B, or Qwen/Qwen3.5-4B)")
    p.add_argument(
        "--prompt-version",
        choices=["p2-v1", "p2-v2", "p2-v3", "p2-v4"],
        default=POINTER_PROMPT_VERSION,
        help="p2-v1 (Causal Pure-Pointer with structural markers, default), p2-v3 (Markerless), p2-v4 (Question-First), or p2-v2 (Hybrid)",
    )
    p.add_argument(
        "--bidirectional-full-attention",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Unmask causal attention on full-attention layers (default: False to preserve causal 1D RoPE OOD generalization)",
    )
    p.add_argument(
        "--detach-unsupervised-pair-anchor",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Detach supervised base anchor on probe_only coupled pairs so random probes never corrupt base predictions (default: True)",
    )
    p.add_argument("--model-version", default="2.1.1", help="Model version tag (2.1.x for experiments; 2.1/2.2 only for finalized releases)")
    p.add_argument(
        "--train-mode",
        choices=["full", "lora", "last_k_full"],
        default="lora",
        help="lora (default r=32 for OOD preservation), last_k_full (detached prefix + last K layers), or full",
    )
    p.add_argument("--keep-num-layers", type=int, default=0, help="Truncate backbone to first N layers (0 = keep all; e.g. 20 for 2B L-4, 28 for 4B L-4)")
    p.add_argument("--unfreeze-last-k-layers", type=int, default=4, help="Number of final kept layers opened in Phase 2 under --train-mode last_k_full")
    p.add_argument("--evidence-layer-indices", default="", help="Comma-separated 0-based decoder layer indices after which to insert EvidenceRereadBlock (e.g. '15' for 2B layer 16)")
    p.add_argument("--evidence-proj-dim", type=int, default=256)
    p.add_argument("--evidence-heads", type=int, default=4)
    p.add_argument("--evidence-chunk-size", type=int, default=16, help="State token pooling chunk size (test 4, 8, 16 per P1-01)")
    p.add_argument("--evidence-gate-init", type=float, default=0.01)
    p.add_argument("--lr-marker", type=float, default=0.0, help="Optional separate LR for marker_embeddings (0.0 = use lr_head)")
    p.add_argument("--lr-evidence", type=float, default=0.0, help="Optional separate LR for EvidenceRereadBlock (0.0 = use lr_head)")
    p.add_argument("--lr-norm", type=float, default=0.0, help="Optional separate LR for backbone.norm (0.0 = use lr_head)")
    p.add_argument("--train-jsonl", required=True, help="Train JSONL path")
    p.add_argument("--dev-jsonl", required=True, help="Primary bilingual dev JSONL path")
    p.add_argument("--extra-dev-jsonl", default="", help="Optional extended dev JSONL path")
    p.add_argument("--teacher-parquet-dirs", default="", help="Optional comma-separated Parquet teacher shard dirs")
    p.add_argument("--output-dir", required=True, help="Output directory for checkpoints and summary.json")
    p.add_argument("--merge-bf16-dir", default="", help="Optional path to export merged BF16 checkpoint after training")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--micro-batch-size", type=int, default=8)
    p.add_argument(
        "--max-micro-batch-tokens",
        type=int,
        default=0,
        help="Optional padded token cap per micro-batch (0 = disabled); prevents long-context OOM while keeping short batches full",
    )
    p.add_argument("--grad-accum-steps", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=24)
    p.add_argument("--eval-every-steps", type=int, default=100)
    p.add_argument("--phase1-fraction", type=float, default=0.10)
    p.add_argument("--phase1-steps-override", type=int, default=0)
    p.add_argument("--phase2-warmup-ratio", type=float, default=0.10, help="Linear warmup fraction at Phase-2 start to avoid gradient spikes")
    p.add_argument("--lr-head-p1", type=float, default=1e-3)
    p.add_argument("--lr-head-p2", type=float, default=3e-4)
    p.add_argument("--lr-backbone", type=float, default=0.0, help="0.0 auto-selects 2e-5 (full) or 1e-4 (lora)")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--alpha-ce", type=float, default=0.5)
    p.add_argument("--lambda-brier", type=float, default=0.25)
    p.add_argument("--lambda-pair", type=float, default=0.35)
    p.add_argument(
        "--lambda-pair-tv",
        type=float,
        default=0.0,
        help="Optional Smooth Total-Variation probability gap weight on coupled pairs (0.0 = pure proven p2-b2+ JSD)",
    )
    p.add_argument("--lambda-emd", type=float, default=0.15)
    p.add_argument("--lambda-ptr-aux", type=float, default=0.20, help="Auxiliary standalone pointer loss weight under p2-v2 hybrid mode")
    p.add_argument(
        "--gate-wrong-teacher",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Drop teacher KD/Brier/EMD on rows where argmax(teacher) != gold_id (default: False to preserve full 18,090 soft & derived 27B uncertainty targets)",
    )
    p.add_argument(
        "--gold-label-smoothing",
        type=float,
        default=0.0,
        help="Calibrated soft gold target smoothing (default: 0.0 when distilling full soft 27B teachers)",
    )
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--proj-dim", type=int, default=256)
    p.add_argument("--residual-dim", type=int, default=256)
    p.add_argument("--num-fusion-layers", type=int, default=1, help="Number of backbone layers fused by the pointer head (1 = final layer default in v2.2)")
    p.add_argument("--layer-fusion-stride", type=int, default=4, help="Stride between fused layers ending at final layer (4 hits Qwen3.5 Full-Attention layers)")
    p.add_argument("--cross-option-layers", type=int, default=1, help="Number of set-equivariant bidirectional cross-option blocks (0 = v2.0)")
    p.add_argument("--cross-option-heads", type=int, default=4, help="Attention heads per cross-option block")
    p.add_argument("--cross-option-ffn-dim", type=int, default=0, help="FFN hidden dim per cross-option block (0 = 2 * proj_dim)")
    p.add_argument("--cross-option-gate-init", type=float, default=0.1, help="Initial residual gate for CrossOptionBlock (0.1 gives active step-1 gradients)")
    p.add_argument("--max-prompt-tokens", type=int, default=DEFAULT_POINTER_MAX_PROMPT_TOKENS)
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--adam8bit", action="store_true")
    p.add_argument(
        "--device",
        choices=["auto", "tpu", "cuda", "cpu"],
        default="auto",
        help="Target accelerator ('auto' prefers torch_tpu -> torch_xla -> cuda -> cpu)",
    )
    p.add_argument(
        "--tpu-static-shapes",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Pad batches to static TPU/XLA (B, T, K) buckets (default: auto-enabled on TPU)",
    )
    p.add_argument(
        "--tpu-seq-buckets",
        default=",".join(str(x) for x in DEFAULT_TPU_SEQ_BUCKETS),
        help="Comma-separated static sequence buckets (multiples of 64) for TPU training",
    )
    p.add_argument(
        "--tpu-k-buckets",
        default=",".join(str(x) for x in DEFAULT_TPU_K_BUCKETS),
        help="Comma-separated static K buckets for TPU training",
    )
    p.add_argument(
        "--compile-model",
        action="store_true",
        help="Wrap model forward with torch.compile(backend='tpu' on TorchTPU, 'openxla' on XLA, default on CUDA)",
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--max-train-samples", type=int, default=0)
    p.add_argument(
        "--max-steps-stop",
        type=int,
        default=0,
        help="Optional early stop after N optimizer steps (e.g. 100 for Section 14 VRAM/throughput calibration)",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    import torch

    runtime = detect_accelerator(args.device)
    device = runtime.device
    dtype = runtime.dtype

    # P1-02: set all RNG seeds strictly BEFORE initializing model weights & LoRA adapters
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    seed_accelerator(args.seed, device)

    default_lr_bb = 1e-5 if args.train_mode == "last_k_full" else (2e-5 if args.train_mode == "full" else 1e-4)
    lr_backbone = args.lr_backbone if args.lr_backbone > 0.0 else default_lr_bb
    ev_indices = (
        parse_int_buckets(args.evidence_layer_indices)
        if args.evidence_layer_indices.strip()
        else ()
    )
    extra_info = (
        f"kernels={verify_qwen35_kernels()}"
        if runtime.is_cuda
        else f"runtime={runtime.kind} hw={runtime.hardware_name!r} chips={runtime.device_count}"
    )

    print(
        f"[train_pointer_v2] model_version={args.model_version} base_model={args.base_model} "
        f"train_mode={args.train_mode} keep_num_layers={args.keep_num_layers} "
        f"evidence_layer_indices={list(ev_indices)} chunk_size={args.evidence_chunk_size} "
        f"device={device} dtype={dtype} lr_backbone={lr_backbone} {extra_info}",
        flush=True,
    )

    model, tokenizer = PieDecisionPointerModel.from_base_pretrained(
        args.base_model,
        dtype=dtype,
        model_version=args.model_version,
        prompt_version=args.prompt_version,
        train_mode=args.train_mode,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        proj_dim=args.proj_dim,
        residual_dim=args.residual_dim,
        num_fusion_layers=args.num_fusion_layers,
        layer_fusion_stride=args.layer_fusion_stride,
        cross_option_layers=args.cross_option_layers,
        cross_option_heads=args.cross_option_heads,
        cross_option_ffn_dim=args.cross_option_ffn_dim,
        cross_option_gate_init=args.cross_option_gate_init,
        max_prompt_tokens=args.max_prompt_tokens,
        gradient_checkpointing=args.gradient_checkpointing,
        bidirectional_full_attention=args.bidirectional_full_attention,
        keep_num_layers=args.keep_num_layers,
        unfreeze_last_k_layers=args.unfreeze_last_k_layers,
        evidence_layer_indices=ev_indices,
        evidence_proj_dim=args.evidence_proj_dim,
        evidence_heads=args.evidence_heads,
        evidence_chunk_size=args.evidence_chunk_size,
        evidence_gate_init=args.evidence_gate_init,
    )
    head_params = sum(p.numel() for p in model.head.parameters())
    ev_params = sum(p.numel() for p in model.evidence_blocks.parameters())
    print(
        f"[train_pointer_v2] model_version={model.config.model_version} prompt_version={model.config.prompt_version} "
        f"kept_layers={len(model.get_decoder_layers())}/{model.config.original_num_hidden_layers} "
        f"evidence_layers={list(model.config.evidence_layer_indices)} ev_params={ev_params:,} "
        f"cross_option_layers={model.config.cross_option_layers} head_params={head_params:,}",
        flush=True,
    )
    if runtime.kind != "cpu":
        model.to(device)
        model.head.to(device=device, dtype=torch.float32)
        if len(model.evidence_blocks) > 0:
            model.evidence_blocks.to(device=device, dtype=torch.float32)

    train_samples, inline_teachers = load_samples_and_inline_teachers(Path(args.train_jsonl))
    teacher_logp: dict[str, list[float]] = {}
    if args.teacher_parquet_dirs:
        teacher_logp.update(load_teacher_parquet_dirs(args.teacher_parquet_dirs))
    teacher_logp.update(inline_teachers)
    for s in train_samples:
        meta = s.metadata or {}
        b2m = meta.get("b2_pair")
        if meta.get("teacher_dropped") or (isinstance(b2m, dict) and b2m.get("probe_only")):
            teacher_logp.pop(s.sample_id, None)
    if args.max_train_samples > 0:
        rng_sub = random.Random(args.seed)
        idxs = list(range(len(train_samples)))
        rng_sub.shuffle(idxs)
        train_samples = [train_samples[i] for i in idxs[: args.max_train_samples]]

    dev_samples, _ = load_samples_and_inline_teachers(Path(args.dev_jsonl))
    extra_dev_samples: list[DecisionSample] = []
    if args.extra_dev_jsonl:
        extra_dev_samples, _ = load_samples_and_inline_teachers(Path(args.extra_dev_jsonl))

    summary = run_pointer_training_loop(
        model=model,
        tokenizer=tokenizer,
        train_samples=train_samples,
        teacher_logp=teacher_logp,
        dev_samples=dev_samples,
        extra_dev_samples=extra_dev_samples,
        output_dir=Path(args.output_dir),
        merge_bf16_dir=Path(args.merge_bf16_dir) if args.merge_bf16_dir else None,
        epochs=args.epochs,
        micro_batch_size=args.micro_batch_size,
        max_micro_batch_tokens=args.max_micro_batch_tokens,
        grad_accum_steps=args.grad_accum_steps,
        eval_batch_size=args.eval_batch_size,
        eval_every_steps=args.eval_every_steps,
        phase1_fraction=args.phase1_fraction,
        phase1_steps_override=args.phase1_steps_override,
        phase2_warmup_ratio=args.phase2_warmup_ratio,
        lr_head_p1=args.lr_head_p1,
        lr_head_p2=args.lr_head_p2,
        lr_backbone=lr_backbone,
        lr_marker=args.lr_marker if args.lr_marker > 0.0 else None,
        lr_evidence=args.lr_evidence if args.lr_evidence > 0.0 else None,
        lr_norm=args.lr_norm if args.lr_norm > 0.0 else None,
        weight_decay=args.weight_decay,
        temperature=args.temperature,
        alpha_ce=args.alpha_ce,
        lambda_brier=args.lambda_brier,
        lambda_pair=args.lambda_pair,
        lambda_pair_tv=args.lambda_pair_tv,
        lambda_emd=args.lambda_emd,
        lambda_ptr_aux=args.lambda_ptr_aux,
        gate_wrong_teacher=args.gate_wrong_teacher,
        gold_label_smoothing=args.gold_label_smoothing,
        detach_unsupervised_pair_anchor=args.detach_unsupervised_pair_anchor,
        max_prompt_tokens=args.max_prompt_tokens,
        use_adam8bit=args.adam8bit,
        resume=args.resume,
        seed=args.seed,
        max_steps_stop=args.max_steps_stop,
        tpu_static_shapes=args.tpu_static_shapes,
        tpu_seq_buckets=parse_int_buckets(args.tpu_seq_buckets),
        tpu_k_buckets=parse_int_buckets(args.tpu_k_buckets),
        compile_model=args.compile_model,
    )
    print("DONE:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
