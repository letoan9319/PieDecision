"""Modal H100! student LoRA training job (Decision B1 masked variable-K loss + resume checkpoints)."""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any

import modal
import numpy as np

from jobs.common import (
    DATASETS_DIR,
    DATASETS_VOL,
    MODEL_CACHE_DIR,
    MODEL_CACHE_VOL,
    RUNS_DIR,
    RUNS_VOL,
    compute_cost_summary,
    load_causal_lm_for_text,
    load_configs_in_container,
    model_snapshot_dir,
    optional_hf_secrets,
    prepare_verified_prompt_tokens,
    train_qwen35_image,
)

app = modal.App("piedecision-train")


@app.function(
    image=train_qwen35_image(),
    gpu="H100!",
    cpu=4.0,
    memory=65536,
    min_containers=0,
    max_containers=1,
    startup_timeout=900,
    timeout=7200,
    secrets=optional_hf_secrets(),
    volumes={
        MODEL_CACHE_DIR: MODEL_CACHE_VOL.read_only(),
        DATASETS_DIR: DATASETS_VOL.read_only(),
        RUNS_DIR: RUNS_VOL,
    },
)
def train_student_lora(
    student_key: str = "qwen35_0_8b",
    experiment: str = "S",
    dataset_version: str = "v1",
    train_split: str = "train_pilot",
    dev_split: str = "dev",
    extra_dev_split: str = "",
    teacher_labels_relpath: str = "",
    run_id: str = "s08b-sanity-01",
    epochs: int = 2,
    micro_batch_size: int = 8,
    grad_accum_steps: int = 8,
    eval_batch_size: int = 32,
    eval_every_steps: int = 100,
    max_train_samples: int = 0,
    learning_rate: float = 1e-4,
    temperature: float = 2.0,
    alpha_ce: float = 0.5,
    valid_mass_weight: float = 0.05,
    lambda_pair: float = 0.25,
    lambda_emd: float = 0.15,
    include_mlp: bool = True,
    seed: int = 17,
    resume: bool = False,
    allow_slow_kernels: bool = False,
) -> dict[str, Any]:
    """Run Z (zero-shot) or LoRA distillation experiments (S/G/M/H/D/L/B2) with checkpointing."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

    from piedecision.data import load_dataset_jsonl, read_teacher_shard
    from piedecision.dataset_v1 import DEV_NOVEL_SCHEMA_FAMILIES
    from piedecision.distill import (
        CoupledPairSpec,
        DistillBatchItem,
        build_padded_batch_arrays,
        compute_b1_distillation_loss_torch,
        compute_b2_coupled_loss_torch,
        derive_partner_teacher_logp,
        plan_paired_micro_batches,
        resolve_lora_target_modules,
        verify_qwen35_kernels,
    )
    from piedecision.evaluate import PredictionRecord, compute_six_cell_nll, nll_for_record
    from piedecision.fixtures import load_v0_fixtures
    from piedecision.prompts import DEFAULT_CODES, VerifiedCodeTokens, render_prompt
    from piedecision.scoring import aggregate_permutation_passes, softmax_from_logp

    t_start = time.perf_counter()
    MODEL_CACHE_VOL.reload()
    DATASETS_VOL.reload()
    RUNS_VOL.reload()

    kernel_status = verify_qwen35_kernels()
    if not allow_slow_kernels and not all(kernel_status.values()):
        raise RuntimeError(
            f"Required Qwen3.5 Gated DeltaNet kernels missing: {kernel_status}. "
            "Install causal-conv1d and flash-linear-attention or pass --allow-slow-kernels."
        )

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    models_cfg, exp_cfg = load_configs_in_container()
    spec = models_cfg["models"][student_key]
    snapshot_path = model_snapshot_dir(student_key, spec["revision"])
    if not snapshot_path.is_dir():
        raise FileNotFoundError(
            f"Student snapshot missing at {snapshot_path}. Run cache_models.py first."
        )

    max_prompt_tokens = int(exp_cfg["prompt_contract"]["max_prompt_tokens"])
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot_path))
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    def _forward_last_real_logits(
        active_model: Any,
        input_ids: Any,
        attention_mask: Any,
        last_pos: Any,
    ) -> Any:
        """Compute last-real-token logits under right-padding without materializing [B, T, V].

        Right-padding guarantees token 0 is always unmasked for every row, preventing
        all-masked FlashAttention/SDPA query tiles (pad_count >= 128) from producing
        NaN dQ gradients in backward while matching unpadded single-sequence positions.
        """
        inner = active_model.get_base_model() if hasattr(active_model, "get_base_model") else active_model
        backbone = getattr(inner, "model", None)
        lm_head = getattr(inner, "lm_head", None)
        bsz_idx = torch.arange(input_ids.shape[0], device=input_ids.device)
        if backbone is not None and lm_head is not None:
            out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            return lm_head(out.last_hidden_state[bsz_idx, last_pos, :])
        out = active_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        return out.logits[bsz_idx, last_pos, :]

    model = load_causal_lm_for_text(
        snapshot_path,
        dtype=torch.bfloat16,
        trust_remote_code=bool(spec.get("trust_remote_code", False)),
    )

    # Load datasets
    train_samples = (
        load_v0_fixtures()
        if train_split == "fixtures"
        else load_dataset_jsonl(Path(DATASETS_DIR) / dataset_version / f"{train_split}.jsonl")
    )
    dev_samples = (
        load_v0_fixtures()
        if dev_split == "fixtures"
        else load_dataset_jsonl(Path(DATASETS_DIR) / dataset_version / f"{dev_split}.jsonl")
    )

    exp_code = experiment.upper()
    # Section 7.3: G and M train strictly on the gold-labeled subset (7,000); H and D use all 10,000
    if exp_code in ("G", "M", "S"):
        train_samples = [s for s in train_samples if s.gold_id is not None]
    if max_train_samples > 0:
        rng_sub = random.Random(seed)
        indices = list(range(len(train_samples)))
        rng_sub.shuffle(indices)
        train_samples = [train_samples[i] for i in indices[:max_train_samples]]

    # Optionally load cached teacher Parquet labels (supports comma-separated directories)
    teacher_logp_by_sample: dict[str, list[float]] = {}
    if teacher_labels_relpath:
        passes_by_sample: dict[str, list[np.ndarray]] = {}
        for rel in [r.strip() for r in teacher_labels_relpath.split(",") if r.strip()]:
            label_dir = Path(RUNS_DIR) / rel
            if not label_dir.is_dir():
                raise FileNotFoundError(f"Teacher label dir missing: {label_dir}")
            for pq_file in sorted(label_dir.glob("shard_*.parquet")):
                for row in read_teacher_shard(pq_file):
                    passes_by_sample.setdefault(row.sample_id, []).append(
                        np.asarray(row.logp_vocab, dtype=np.float64)
                    )
        for sid, lp_list in passes_by_sample.items():
            if len(lp_list) == 1:
                teacher_logp_by_sample[sid] = [float(x) for x in lp_list[0].tolist()]
            else:
                # Preserve T=1 averaged probability as log-probabilities for downstream T scaling
                avg_p = aggregate_permutation_passes(lp_list, temperature=1.0)
                teacher_logp_by_sample[sid] = [
                    float(math.log(max(float(p), 1e-12))) for p in avg_p.tolist()
                ]

    # Analytically derive exact Bayes/Kolmogorov teacher logprobs for coupled b2 partner rows
    pair_links: list[tuple[str, str]] = []
    derived_partner_teachers = 0
    for s in train_samples:
        b2_meta = (s.metadata or {}).get("b2_pair")
        if not isinstance(b2_meta, dict):
            continue
        base_id = str(b2_meta["base_sample_id"])
        pair_links.append((base_id, s.sample_id))
        if s.sample_id not in teacher_logp_by_sample and base_id in teacher_logp_by_sample:
            derived = derive_partner_teacher_logp(
                teacher_logp_by_sample[base_id],
                pair_kind=b2_meta["pair_kind"],
                event_mask=b2_meta.get("event_mask"),
                keep_indices=b2_meta.get("keep_indices"),
            )
            teacher_logp_by_sample[s.sample_id] = [float(x) for x in derived.tolist()]
            derived_partner_teachers += 1
    print(
        f"[train] exp={exp_code} train={len(train_samples)} teacher_loaded={len(teacher_logp_by_sample)} "
        f"pairs={len(pair_links)} derived_partner_teachers={derived_partner_teachers}",
        flush=True,
    )

    # Verify single-token codes + newline boundary non-merging once so train loop encodes 1x/sample
    code_token_id_map: dict[str, int] = {}
    nl_ids = list(tokenizer.encode("\n", add_special_tokens=False))
    newline_boundary_safe = len(nl_ids) >= 1 and spec.get("tokenizer_backend") != "qwen4_tiktoken"
    for c in DEFAULT_CODES:
        c_ids = list(tokenizer.encode(c, add_special_tokens=False))
        if len(c_ids) != 1:
            newline_boundary_safe = False
            break
        code_token_id_map[c] = int(c_ids[0])
        if newline_boundary_safe and list(tokenizer.encode("\n" + c, add_special_tokens=False)) != nl_ids + c_ids:
            newline_boundary_safe = False

    def _fast_verified_tokens(rp: Any) -> VerifiedCodeTokens:
        if newline_boundary_safe:
            from jobs.common import render_chat_prefix_no_thinking

            prefix_text, _ = render_chat_prefix_no_thinking(tokenizer, rp.user_prompt, spec)
            if prefix_text.endswith("\n"):
                prefix_ids = list(tokenizer.encode(prefix_text, add_special_tokens=False))
                if len(prefix_ids) <= max_prompt_tokens:
                    tids = [code_token_id_map[c] for c in rp.codes_by_option]
                    return VerifiedCodeTokens(
                        prefix_ids=prefix_ids,
                        code_to_token_id={c: code_token_id_map[c] for c in rp.codes_by_option},
                        token_ids_by_option=tids,
                    )
        return prepare_verified_prompt_tokens(
            tokenizer, rp, spec, max_prompt_tokens=max_prompt_tokens
        )[0]

    # Pre-tokenize optional extra_dev_split (e.g. v1_2/dev_ext qualitative Score + NLI)
    cached_extra_dev_items = []
    if extra_dev_split:
        extra_dev_samples = load_dataset_jsonl(
            Path(DATASETS_DIR) / dataset_version / f"{extra_dev_split}.jsonl"
        )
        for s in extra_dev_samples:
            rp = render_prompt(s.state, s.question, permutation=0, seed=seed, sample_id=s.sample_id)
            v, _ = prepare_verified_prompt_tokens(
                tokenizer, rp, spec, max_prompt_tokens=max_prompt_tokens
            )
            cached_extra_dev_items.append((s, rp, v))
    extra_dev_order = sorted(
        range(len(cached_extra_dev_items)),
        key=lambda i: len(cached_extra_dev_items[i][2].prefix_ids),
    )

    def evaluate_extra_dev(active_model: Any) -> dict[str, Any] | None:
        if not cached_extra_dev_items:
            return None
        active_model.eval()
        recs: list[PredictionRecord | None] = [None] * len(cached_extra_dev_items)
        pad_id = int(tokenizer.pad_token_id)
        with torch.inference_mode():
            for start in range(0, len(extra_dev_order), eval_batch_size):
                idxs = extra_dev_order[start : start + eval_batch_size]
                chunk = [cached_extra_dev_items[i] for i in idxs]
                max_len = max(len(v.prefix_ids) for _, _, v in chunk)
                padded = [v.prefix_ids + [pad_id] * (max_len - len(v.prefix_ids)) for _, _, v in chunk]
                attn = [[1] * len(v.prefix_ids) + [0] * (max_len - len(v.prefix_ids)) for _, _, v in chunk]
                last_pos = [len(v.prefix_ids) - 1 for _, _, v in chunk]
                inp = torch.tensor(padded, dtype=torch.long, device="cuda")
                am = torch.tensor(attn, dtype=torch.long, device="cuda")
                lp_t = torch.tensor(last_pos, dtype=torch.long, device="cuda")
                last_logits = _forward_last_real_logits(active_model, inp, am, lp_t).float()
                lse = torch.logsumexp(last_logits, dim=-1)
                for row_i, (orig_idx, (s, rp, v)) in enumerate(zip(idxs, chunk, strict=True)):
                    tids = torch.tensor(v.token_ids_by_option, dtype=torch.long, device="cuda")
                    ell = (last_logits[row_i, tids] - lse[row_i]).cpu().numpy()
                    vm = float(np.exp(np.logaddexp.reduce(ell)))
                    probs = softmax_from_logp(ell, temperature=1.0)
                    level_vals = (
                        [float(lv.value) for lv in s.question.levels]
                        if s.question.type == "score"
                        else None
                    )
                    recs[orig_idx] = PredictionRecord(
                        sample_id=s.sample_id,
                        group_id=s.group_id,
                        schema_family=s.schema_family,
                        kind=s.question.type,
                        state_lang=s.state_lang,
                        option_ids=rp.canonical_option_ids,
                        probs=probs,
                        logp_canonical=ell,
                        gold_id=str(s.gold_id),
                        level_values=level_vals,
                        valid_mass=vm,
                    )
        final_recs = [r for r in recs if r is not None]
        nlls = [nll_for_record(r) for r in final_recs]
        score_recs = [r for r in final_recs if r.kind == "score"]
        score_acc = (
            float(np.mean([1.0 if r.option_ids[int(np.argmax(r.probs))] == r.gold_id else 0.0 for r in score_recs]))
            if score_recs
            else None
        )
        score_mae = (
            float(
                np.mean(
                    [
                        abs(
                            float(np.dot(r.probs, np.asarray(r.level_values, dtype=np.float64)))
                            - float(r.level_values[r.option_ids.index(r.gold_id)])
                        )
                        for r in score_recs
                        if r.level_values is not None
                    ]
                )
            )
            if score_recs
            else None
        )
        return {
            "n": len(final_recs),
            "mean_nll": round(float(np.mean(nlls)), 5),
            "score_n": len(score_recs),
            "score_acc": round(score_acc, 4) if score_acc is not None else None,
            "score_mae": round(score_mae, 4) if score_mae is not None else None,
            "mean_valid_mass": round(float(np.mean([r.valid_mass for r in final_recs])), 5),
        }

    # Pre-tokenize dev split ONCE with full verification (saves redundant CPU tokenization on every eval)
    cached_dev_items = []
    for s in dev_samples:
        rp = render_prompt(s.state, s.question, permutation=0, seed=seed, sample_id=s.sample_id)
        v, _ = prepare_verified_prompt_tokens(
            tokenizer, rp, spec, max_prompt_tokens=max_prompt_tokens
        )
        cached_dev_items.append((s, rp, v))
    # Sort indices by prompt length for minimal padding waste during batched eval (restore order for records)
    dev_len_order = sorted(range(len(cached_dev_items)), key=lambda i: len(cached_dev_items[i][2].prefix_ids))

    def evaluate_dev(active_model: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        active_model.eval()
        records_by_idx: list[PredictionRecord | None] = [None] * len(cached_dev_items)
        pred_rows_by_idx: list[dict[str, Any] | None] = [None] * len(cached_dev_items)
        pad_id = int(tokenizer.pad_token_id)
        with torch.inference_mode():
            for start in range(0, len(dev_len_order), eval_batch_size):
                idxs = dev_len_order[start : start + eval_batch_size]
                chunk = [cached_dev_items[i] for i in idxs]
                max_len = max(len(v.prefix_ids) for _, _, v in chunk)
                padded = [v.prefix_ids + [pad_id] * (max_len - len(v.prefix_ids)) for _, _, v in chunk]
                attn = [[1] * len(v.prefix_ids) + [0] * (max_len - len(v.prefix_ids)) for _, _, v in chunk]
                last_pos = [len(v.prefix_ids) - 1 for _, _, v in chunk]
                inp = torch.tensor(padded, dtype=torch.long, device="cuda")
                am = torch.tensor(attn, dtype=torch.long, device="cuda")
                lp_t = torch.tensor(last_pos, dtype=torch.long, device="cuda")
                last_logits = _forward_last_real_logits(active_model, inp, am, lp_t).float()
                lse = torch.logsumexp(last_logits, dim=-1)
                for row_i, (orig_idx, (s, rp, v)) in enumerate(zip(idxs, chunk, strict=True)):
                    tids = torch.tensor(v.token_ids_by_option, dtype=torch.long, device="cuda")
                    ell = (last_logits[row_i, tids] - lse[row_i]).cpu().numpy()
                    vm = float(np.exp(np.logaddexp.reduce(ell)))
                    probs = softmax_from_logp(ell, temperature=1.0)
                    level_vals = (
                        [float(lv.value) for lv in s.question.levels]
                        if s.question.type == "score"
                        else None
                    )
                    records_by_idx[orig_idx] = PredictionRecord(
                        sample_id=s.sample_id,
                        group_id=s.group_id,
                        schema_family=s.schema_family,
                        kind=s.question.type,
                        state_lang=s.state_lang,
                        option_ids=rp.canonical_option_ids,
                        probs=probs,
                        logp_canonical=ell,
                        gold_id=str(s.gold_id),
                        level_values=level_vals,
                        valid_mass=vm,
                    )
                    pred_rows_by_idx[orig_idx] = {
                        "sample_id": s.sample_id,
                        "group_id": s.group_id,
                        "schema_family": s.schema_family,
                        "is_novel": s.schema_family in DEV_NOVEL_SCHEMA_FAMILIES,
                        "kind": s.question.type,
                        "state_lang": s.state_lang,
                        "option_ids": rp.canonical_option_ids,
                        "probs": [float(x) for x in probs.tolist()],
                        "logp_canonical": [float(x) for x in ell.tolist()],
                        "gold_id": str(s.gold_id),
                        "level_values": level_vals,
                        "valid_mass": vm,
                    }

        records = [r for r in records_by_idx if r is not None]
        pred_rows = [r for r in pred_rows_by_idx if r is not None]

        def _pack_eval(recs: list[PredictionRecord]) -> dict[str, Any]:
            ev = compute_six_cell_nll(recs)
            return {
                "n": len(recs),
                "six_cell_nll": ev.six_cell_nll,
                "cell_nlls": ev.cell_nlls,
                "choice_accuracy": ev.choice_accuracy,
                "choice_accuracy_by_lang": ev.choice_accuracy_by_lang,
                "noul_brier": ev.noul_brier,
                "score_mae": ev.score_mae,
                "mean_valid_mass": ev.mean_valid_mass,
            }

        metrics = _pack_eval(records)
        novel_recs = [r for r in records if r.schema_family in DEV_NOVEL_SCHEMA_FAMILIES]
        seen_recs = [r for r in records if r.schema_family not in DEV_NOVEL_SCHEMA_FAMILIES]
        if novel_recs and seen_recs:
            metrics["seen"] = _pack_eval(seen_recs)
            metrics["novel"] = _pack_eval(novel_recs)
        return metrics, pred_rows

    def _save_pred_rows(rows: list[dict[str, Any]], path: Path) -> None:
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    run_dir = Path(RUNS_DIR) / "train" / student_key / f"{experiment}_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Experiment Z: zero-shot evaluation only
    if experiment.upper() == "Z":
        dev_metrics, pred_rows = evaluate_dev(model)
        _save_pred_rows(pred_rows, run_dir / "best_dev_predictions.jsonl")
        billable_s = time.perf_counter() - t_start
        summary = {
            "experiment": "Z",
            "student_key": student_key,
            "run_id": run_id,
            "kernel_status": kernel_status,
            "dev_metrics": dev_metrics,
            "cost": compute_cost_summary(
                gpu="H100!",
                cpu=4.0,
                memory_mib=65536,
                billable_seconds=billable_s,
                unique_accepted_decisions=len(dev_samples),
            ),
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        RUNS_VOL.commit()
        return summary

    # Attach LoRA strictly to inspected text-backbone modules (Attention + DeltaNet + optional MLP)
    lora_defaults = spec.get("lora_defaults", {})
    plan = resolve_lora_target_modules(
        (name for name, _ in model.named_modules()),
        include_mlp=include_mlp,
        exclude_substrings=lora_defaults.get("exclude_path_substrings", ["vision", "visual"]),
    )
    if not plan.matched_module_paths:
        raise RuntimeError(f"No LoRA target modules matched for {student_key}")

    lora_cfg = LoraConfig(
        r=int(lora_defaults.get("r", 16)),
        lora_alpha=int(lora_defaults.get("lora_alpha", 32)),
        lora_dropout=float(lora_defaults.get("lora_dropout", 0.05)),
        bias="none",
        target_modules=plan.matched_module_paths,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    use_kd = exp_code in ("S", "M", "D", "L", "B2")
    use_b2 = exp_code == "B2"
    use_hard_teacher = exp_code == "H"
    sample_by_id = {s.sample_id: s for s in train_samples}

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=learning_rate,
        weight_decay=float(exp_cfg["distillation"]["weight_decay"]),
    )
    if use_b2 and pair_links:
        est_mbs = len(
            plan_paired_micro_batches(
                [s.sample_id for s in train_samples],
                pair_links,
                micro_batch_size=micro_batch_size,
                seed=seed,
            )
        )
        steps_per_epoch = max(1, math.ceil(est_mbs / grad_accum_steps))
    else:
        steps_per_epoch = max(1, math.ceil(len(train_samples) / (micro_batch_size * grad_accum_steps)))
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(total_steps * float(exp_cfg["distillation"]["warmup_ratio"])))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    start_epoch = 0
    global_step = 0
    best_nll = float("inf")
    ckpt_state_path = run_dir / "trainer_state.pt"
    if resume and ckpt_state_path.is_file():
        state = torch.load(ckpt_state_path, map_location="cuda")
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"])
        global_step = int(state["global_step"])
        best_nll = float(state["best_nll"])
        adapter_dir = run_dir / "latest_adapter"
        if adapter_dir.is_dir():
            model.load_adapter(str(adapter_dir), adapter_name="default")

    eval_every = (
        int(eval_every_steps)
        if eval_every_steps > 0
        else int(exp_cfg["distillation"]["eval_every_steps"])
    )
    grad_clip = float(exp_cfg["distillation"]["grad_clip_norm"])
    effective_tokens = 0
    history: list[dict[str, Any]] = []
    best_pred_rows: list[dict[str, Any]] = []

    for epoch in range(start_epoch, epochs):
        model.train()
        if use_b2 and pair_links:
            mb_id_batches = plan_paired_micro_batches(
                [s.sample_id for s in train_samples],
                pair_links,
                micro_batch_size=micro_batch_size,
                seed=seed + epoch,
            )
            epoch_batches = [[sample_by_id[sid] for sid in b] for b in mb_id_batches]
        else:
            order = list(range(len(train_samples)))
            random.Random(seed + epoch).shuffle(order)
            epoch_batches = [
                [train_samples[i] for i in order[st : st + micro_batch_size]]
                for st in range(0, len(order), micro_batch_size)
            ]
        optimizer.zero_grad(set_to_none=True)

        total_mbs_epoch = len(epoch_batches)
        win_loss = 0.0
        win_kd = 0.0
        win_ce = 0.0
        win_pair = 0.0
        win_emd = 0.0
        win_vm = 0.0
        win_pairs = 0
        win_mbs = 0
        for mb_pos, batch_samples in enumerate(epoch_batches):
            window_start_mb = (mb_pos // grad_accum_steps) * grad_accum_steps
            window_mbs = min(grad_accum_steps, total_mbs_epoch - window_start_mb)
            prefix_batch: list[list[int]] = []
            distill_items: list[DistillBatchItem] = []
            is_score_flags: list[bool] = []
            pos_in_mb: dict[str, int] = {}

            for local_i, s in enumerate(batch_samples):
                pos_in_mb[s.sample_id] = local_i
                rp = render_prompt(
                    s.state,
                    s.question,
                    permutation=epoch,
                    seed=seed,
                    sample_id=s.sample_id,
                    shuffle_options=True,
                )
                verified = _fast_verified_tokens(rp)
                prefix_batch.append(verified.prefix_ids)
                effective_tokens += len(verified.prefix_ids)

                gold_idx = rp.canonical_option_ids.index(s.gold_id) if s.gold_id else None
                t_lp = teacher_logp_by_sample.get(s.sample_id) if use_kd else None
                if use_hard_teacher and gold_idx is None and s.sample_id in teacher_logp_by_sample:
                    gold_idx = int(np.argmax(teacher_logp_by_sample[s.sample_id]))

                distill_items.append(
                    DistillBatchItem(
                        sample_id=s.sample_id,
                        code_token_ids=verified.token_ids_by_option,
                        teacher_logp_vocab=t_lp,
                        gold_index=gold_idx,
                        is_score=(s.question.type == "score"),
                    )
                )
                is_score_flags.append(s.question.type == "score")

            coupled_specs: list[CoupledPairSpec] = []
            if use_b2:
                for local_b, s in enumerate(batch_samples):
                    b2_meta = (s.metadata or {}).get("b2_pair")
                    if not isinstance(b2_meta, dict):
                        continue
                    base_id = str(b2_meta["base_sample_id"])
                    if base_id not in pos_in_mb:
                        continue
                    local_a = pos_in_mb[base_id]
                    pk = b2_meta["pair_kind"]
                    if pk == "marginal_event":
                        coupled_specs.append(
                            CoupledPairSpec(
                                pair_kind="marginal_event",
                                idx_a=local_a,
                                idx_b=local_b,
                                event_mask=tuple(bool(x) for x in b2_meta["event_mask"]),
                            )
                        )
                    elif pk == "subset_renorm":
                        coupled_specs.append(
                            CoupledPairSpec(
                                pair_kind="subset_renorm",
                                idx_a=local_a,
                                idx_b=local_b,
                                indices=tuple(int(x) for x in b2_meta["keep_indices"]),
                            )
                        )

            max_len = max(len(p) for p in prefix_batch)
            pad_id = int(tokenizer.pad_token_id)
            padded_ids = [p + [pad_id] * (max_len - len(p)) for p in prefix_batch]
            attn_mask = [[1] * len(p) + [0] * (max_len - len(p)) for p in prefix_batch]
            last_pos = [len(p) - 1 for p in prefix_batch]

            input_ids_t = torch.tensor(padded_ids, dtype=torch.long, device="cuda")
            attn_mask_t = torch.tensor(attn_mask, dtype=torch.long, device="cuda")
            last_pos_t = torch.tensor(last_pos, dtype=torch.long, device="cuda")

            arrays = build_padded_batch_arrays(distill_items)
            last_logits_t = _forward_last_real_logits(model, input_ids_t, attn_mask_t, last_pos_t)
            if use_b2:
                loss_dict = compute_b2_coupled_loss_torch(
                    last_logits_t,
                    torch.tensor(arrays["code_token_ids"], dtype=torch.long, device="cuda"),
                    torch.tensor(arrays["mask"], dtype=torch.bool, device="cuda"),
                    teacher_logp_vocab=torch.tensor(
                        arrays["teacher_logp_vocab"], dtype=torch.float32, device="cuda"
                    ),
                    has_teacher=torch.tensor(arrays["has_teacher"], dtype=torch.bool, device="cuda"),
                    gold_indices=torch.tensor(arrays["gold_indices"], dtype=torch.long, device="cuda"),
                    coupled_pairs=coupled_specs,
                    is_score=torch.tensor(is_score_flags, dtype=torch.bool, device="cuda"),
                    temperature=temperature,
                    alpha_ce=alpha_ce,
                    valid_mass_weight=valid_mass_weight,
                    lambda_pair=lambda_pair,
                    lambda_emd=lambda_emd,
                )
            else:
                loss_dict = compute_b1_distillation_loss_torch(
                    last_logits_t,
                    torch.tensor(arrays["code_token_ids"], dtype=torch.long, device="cuda"),
                    torch.tensor(arrays["mask"], dtype=torch.bool, device="cuda"),
                    teacher_logp_vocab=torch.tensor(
                        arrays["teacher_logp_vocab"], dtype=torch.float32, device="cuda"
                    ),
                    has_teacher=torch.tensor(arrays["has_teacher"], dtype=torch.bool, device="cuda"),
                    gold_indices=torch.tensor(arrays["gold_indices"], dtype=torch.long, device="cuda"),
                    temperature=temperature,
                    alpha_ce=alpha_ce,
                    valid_mass_weight=valid_mass_weight,
                )
            if not bool(torch.isfinite(loss_dict["loss"]).item()):
                sids = [s.sample_id for s in batch_samples]
                raise RuntimeError(
                    f"Non-finite loss at epoch={epoch} step={global_step} mb_pos={mb_pos} "
                    f"max_len={max_len} sids={sids} "
                    f"loss={loss_dict['loss'].item()} kd={loss_dict['kd_mean'].item()} "
                    f"ce={loss_dict['ce_mean'].item()} "
                    f"pair={loss_dict['pair_loss_mean'].item() if use_b2 else 0.0} "
                    f"emd={loss_dict['emd_loss_mean'].item() if use_b2 else 0.0} "
                    f"logits_max={float(last_logits_t.abs().max().item())}"
                )
            scaled_loss = loss_dict["loss"] / window_mbs
            scaled_loss.backward()
            win_loss += float(loss_dict["loss"].item())
            win_kd += float(loss_dict["kd_mean"].item())
            win_ce += float(loss_dict["ce_mean"].item())
            win_pair += float(loss_dict["pair_loss_mean"].item()) if use_b2 else 0.0
            win_emd += float(loss_dict["emd_loss_mean"].item()) if use_b2 else 0.0
            win_vm += float(loss_dict["valid_mass_mean"].item())
            win_pairs += len(coupled_specs)
            win_mbs += 1

            mb_idx = mb_pos + 1
            is_accum_boundary = (mb_idx % grad_accum_steps == 0) or (mb_idx == total_mbs_epoch)
            if is_accum_boundary:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip))
                if not math.isfinite(grad_norm):
                    sids = [s.sample_id for s in batch_samples]
                    raise RuntimeError(
                        f"Non-finite grad_norm={grad_norm} before optimizer.step() at "
                        f"epoch={epoch} step={global_step} mb_pos={mb_pos} max_len={max_len} "
                        f"sids={sids} loss={loss_dict['loss'].item()}"
                    )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                denom = max(1, win_mbs)
                step_loss = win_loss / denom
                step_kd = win_kd / denom
                step_ce = win_ce / denom
                step_pair = win_pair / denom
                step_emd = win_emd / denom
                step_vm = win_vm / denom
                step_pairs = win_pairs
                win_loss = win_kd = win_ce = win_pair = win_emd = win_vm = 0.0
                win_pairs = 0
                win_mbs = 0

                if global_step in (1, 5, 20, 50) or global_step % 25 == 0:
                    print(
                        f"[train-log step {global_step}/{total_steps}] "
                        f"loss={step_loss:.4f} kd={step_kd:.4f} ce={step_ce:.4f} "
                        f"pair={step_pair:.4f} (n={step_pairs}) emd={step_emd:.4f} "
                        f"vm={step_vm:.4f} gnorm={grad_norm:.3f}",
                        flush=True,
                    )

                if global_step % eval_every == 0 or (mb_idx == total_mbs_epoch):
                    dev_m, pred_rows = evaluate_dev(model)
                    extra_dev_m = evaluate_extra_dev(model)
                    model.train()
                    selection_nll = (
                        0.5 * float(dev_m["six_cell_nll"]) + 0.5 * float(extra_dev_m["mean_nll"])
                        if extra_dev_m is not None
                        else float(dev_m["six_cell_nll"])
                    )
                    record = {
                        "epoch": epoch,
                        "step": global_step,
                        "loss": step_loss,
                        "kd": step_kd,
                        "ce": step_ce,
                        "pair_loss": step_pair,
                        "pair_count": step_pairs,
                        "emd_loss": step_emd,
                        "valid_mass": step_vm,
                        "grad_norm": grad_norm,
                        "selection_nll": round(selection_nll, 5),
                        "dev": dev_m,
                        "dev_ext": extra_dev_m,
                    }
                    history.append(record)
                    print(
                        f"[step {global_step}/{total_steps}] loss={record['loss']:.4f} "
                        f"pair={record['pair_loss']:.4f} emd={record['emd_loss']:.4f} "
                        f"dev_nll={dev_m['six_cell_nll']:.4f} "
                        f"ext={extra_dev_m}",
                        flush=True,
                    )
                    model.save_pretrained(str(run_dir / "latest_adapter"))
                    if selection_nll < best_nll:
                        best_nll = selection_nll
                        best_pred_rows = pred_rows
                        model.save_pretrained(str(run_dir / "best_adapter"))
                        _save_pred_rows(pred_rows, run_dir / "best_dev_predictions.jsonl")
                    torch.save(
                        {
                            "epoch": epoch,
                            "global_step": global_step,
                            "best_nll": best_nll,
                            "optimizer": optimizer.state_dict(),
                            "scheduler": scheduler.state_dict(),
                        },
                        ckpt_state_path,
                    )
                    RUNS_VOL.commit()

    # Section 7.2 sanity check: verify saved best_adapter reloads with identical predictions
    adapter_reload_check: dict[str, Any] | None = None
    best_adapter_dir = run_dir / "best_adapter"
    if exp_code == "S" and best_adapter_dir.is_dir() and best_pred_rows:
        model.load_adapter(str(best_adapter_dir), adapter_name="reload_check")
        model.set_adapter("reload_check")
        model.eval()
        max_diff = 0.0
        idxs = dev_len_order[: min(eval_batch_size, len(cached_dev_items))]
        chunk = [cached_dev_items[i] for i in idxs]
        pad_id = int(tokenizer.pad_token_id)
        with torch.inference_mode():
            max_len = max(len(v.prefix_ids) for _, _, v in chunk)
            padded = [v.prefix_ids + [pad_id] * (max_len - len(v.prefix_ids)) for _, _, v in chunk]
            attn = [[1] * len(v.prefix_ids) + [0] * (max_len - len(v.prefix_ids)) for _, _, v in chunk]
            last_pos = [len(v.prefix_ids) - 1 for _, _, v in chunk]
            inp = torch.tensor(padded, dtype=torch.long, device="cuda")
            am = torch.tensor(attn, dtype=torch.long, device="cuda")
            lp_t = torch.tensor(last_pos, dtype=torch.long, device="cuda")
            last_logits = _forward_last_real_logits(model, inp, am, lp_t).float()
            lse = torch.logsumexp(last_logits, dim=-1)
            for row_i, (orig_idx, (_, _, v)) in enumerate(zip(idxs, chunk, strict=True)):
                tids = torch.tensor(v.token_ids_by_option, dtype=torch.long, device="cuda")
                ell = (last_logits[row_i, tids] - lse[row_i]).cpu().numpy()
                probs_reloaded = softmax_from_logp(ell, temperature=1.0)
                probs_orig = np.asarray(best_pred_rows[orig_idx]["probs"], dtype=np.float64)
                max_diff = max(max_diff, float(np.max(np.abs(probs_reloaded - probs_orig))))
        adapter_reload_check = {
            "checked_samples": len(chunk),
            "max_abs_prob_diff": round(max_diff, 8),
            "passed": max_diff < 1e-4,
        }

    billable_s = time.perf_counter() - t_start
    summary = {
        "experiment": experiment,
        "student_key": student_key,
        "run_id": run_id,
        "kernel_status": kernel_status,
        "lora_counts_by_group": plan.counts_by_group,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "global_steps": global_step,
        "effective_tokens": effective_tokens,
        "best_dev_six_cell_nll": best_nll,
        "adapter_reload_check": adapter_reload_check,
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
        "history": history,
        "cost": compute_cost_summary(
            gpu="H100!",
            cpu=4.0,
            memory_mib=65536,
            billable_seconds=billable_s,
            unique_accepted_decisions=len(train_samples),
        ),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    RUNS_VOL.commit()
    return summary


@app.local_entrypoint()
def main(
    student: str = "qwen35_0_8b",
    experiment: str = "S",
    dataset_version: str = "v1",
    train_split: str = "train_pilot",
    dev_split: str = "dev",
    extra_dev_split: str = "",
    teacher_labels_relpath: str = "",
    run_id: str = "pilot-01",
    epochs: int = 2,
    micro_batch_size: int = 8,
    grad_accum_steps: int = 8,
    eval_batch_size: int = 32,
    eval_every_steps: int = 100,
    max_train_samples: int = 0,
    learning_rate: float = 1e-4,
    temperature: float = 2.0,
    alpha_ce: float = 0.5,
    valid_mass_weight: float = 0.05,
    lambda_pair: float = 0.25,
    lambda_emd: float = 0.15,
    seed: int = 17,
    resume: bool = False,
    allow_slow_kernels: bool = False,
) -> None:
    """CLI entrypoint: e.g. `modal run jobs/train.py --student qwen35_4b --experiment B2 --dataset-version v1_2`."""
    res = train_student_lora.remote(
        student_key=student,
        experiment=experiment,
        dataset_version=dataset_version,
        train_split=train_split,
        dev_split=dev_split,
        extra_dev_split=extra_dev_split,
        teacher_labels_relpath=teacher_labels_relpath,
        run_id=run_id,
        epochs=epochs,
        micro_batch_size=micro_batch_size,
        grad_accum_steps=grad_accum_steps,
        eval_batch_size=eval_batch_size,
        eval_every_steps=eval_every_steps,
        max_train_samples=max_train_samples,
        learning_rate=learning_rate,
        temperature=temperature,
        alpha_ce=alpha_ce,
        valid_mass_weight=valid_mass_weight,
        lambda_pair=lambda_pair,
        lambda_emd=lambda_emd,
        seed=seed,
        resume=resume,
        allow_slow_kernels=allow_slow_kernels,
    )
    print(json.dumps(res, indent=2))
