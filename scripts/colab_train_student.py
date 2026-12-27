"""Standalone Google Colab / RunPod / local GPU LoRA distillation trainer (B1, B2, B2+).

Supports Tiny (0.8B), Standard (4B), and Pro (9B) on Colab T4/L4/A100 or local CUDA GPUs:
- Right-padding + `_forward_last_real_logits` (eliminates FlashAttention/SDPA left-padding NaN dQ bug
  on mixed short/long batches and avoids materializing [B, T, V] logits).
- Full b2+ coupled-pair log-space JSD loss (`marginal_event`, `subset_renorm`,
  `permutation_equivariant`, `partition_merge`) + ordinal EMD + exact analytical partner teachers.
- Multi-source teacher loading: inline `teacher` JSONL AND/OR comma-separated Parquet shard dirs.
- Hardware-adaptive options: `--qlora-4bit` (fits 9B on L4 24GB / 4B on T4 16GB),
  `--gradient-checkpointing`, `--resume` (Colab Drive timeout recovery), and `--merge-bf16-dir`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from piedecision.data import read_teacher_shard
from piedecision.dataset_v1 import DEV_NOVEL_SCHEMA_FAMILIES
from piedecision.distill import (
    DistillBatchItem,
    build_coupled_pair_specs,
    build_padded_batch_arrays,
    compute_b1_distillation_loss_torch,
    compute_b2_coupled_loss_torch,
    derive_partner_teacher_logp,
    plan_paired_micro_batches,
    resolve_lora_target_modules,
    verify_qwen35_kernels,
)
from piedecision.evaluate import PredictionRecord, compute_six_cell_nll, nll_for_record
from piedecision.prompts import (
    DEFAULT_CODES,
    VerifiedCodeTokens,
    render_prompt,
    verify_option_code_tokens,
)
from piedecision.schema import DecisionSample
from piedecision.scoring import aggregate_permutation_passes, softmax_from_logp


def load_samples_and_inline_teachers(path: Path) -> tuple[list[DecisionSample], dict[str, list[float]]]:
    """Load JSONL DecisionSamples plus any inline `teacher` logprobs (Colab pre-joined format)."""
    samples: list[DecisionSample] = []
    inline_teachers: dict[str, list[float]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            raw = json.loads(line)
            teacher = raw.pop("teacher", None)
            sample = DecisionSample.model_validate(raw)
            samples.append(sample)
            if isinstance(teacher, dict) and "teacher_logp_vocab" in teacher:
                inline_teachers[sample.sample_id] = [float(x) for x in teacher["teacher_logp_vocab"]]
    return samples, inline_teachers


def load_teacher_parquet_dirs(dirs_csv: str) -> dict[str, list[float]]:
    """Load and aggregate teacher Parquet shards from comma-separated directories."""
    if not dirs_csv.strip():
        return {}
    passes_by_sample: dict[str, list[np.ndarray]] = {}
    for raw_dir in [d.strip() for d in dirs_csv.split(",") if d.strip()]:
        p_dir = Path(raw_dir)
        if not p_dir.is_dir():
            raise FileNotFoundError(f"Teacher parquet directory missing: {p_dir}")
        for pq_file in sorted(p_dir.glob("shard_*.parquet")):
            for row in read_teacher_shard(pq_file):
                passes_by_sample.setdefault(row.sample_id, []).append(
                    np.asarray(row.logp_vocab, dtype=np.float64)
                )
    out: dict[str, list[float]] = {}
    for sid, lp_list in passes_by_sample.items():
        if len(lp_list) == 1:
            out[sid] = [float(x) for x in lp_list[0].tolist()]
        else:
            avg_p = aggregate_permutation_passes(lp_list, temperature=1.0)
            out[sid] = [float(math.log(max(float(p), 1e-12))) for p in avg_p.tolist()]
    return out


def load_text_lm(model_name: str, *, dtype: Any, qlora_4bit: bool = False) -> Any:
    from transformers import AutoModelForCausalLM

    load_kwargs: dict[str, Any] = {"device_map": "auto"}
    if qlora_4bit:
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
    else:
        load_kwargs["dtype"] = dtype

    try:
        from transformers import Qwen3_5ForCausalLM

        try:
            model = Qwen3_5ForCausalLM.from_pretrained(model_name, use_kernels=False, **load_kwargs)
        except TypeError:
            model = Qwen3_5ForCausalLM.from_pretrained(model_name, **load_kwargs)
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)

    if qlora_4bit:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    return model


def _forward_last_real_logits(
    active_model: Any,
    input_ids: Any,
    attention_mask: Any,
    last_pos: Any,
) -> Any:
    """Compute last-real-token logits under right-padding without materializing [B, T, V]."""
    import torch

    inner = active_model.get_base_model() if hasattr(active_model, "get_base_model") else active_model
    backbone = getattr(inner, "model", None)
    lm_head = getattr(inner, "lm_head", None)
    bsz_idx = torch.arange(input_ids.shape[0], device=input_ids.device)
    if backbone is not None and lm_head is not None:
        out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        return lm_head(out.last_hidden_state[bsz_idx, last_pos, :])
    out = active_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    return out.logits[bsz_idx, last_pos, :]


def resolve_merge_adapter_dir(
    out_dir: Path,
    *,
    merge_source: str = "best",
) -> tuple[Path | None, str]:
    """Select which saved LoRA adapter directory to load before BF16 merging."""
    if merge_source not in ("best", "latest"):
        raise ValueError(f"Unsupported merge_source={merge_source!r}; expected 'best' or 'latest'")

    best_dir = out_dir / "best_adapter"
    latest_dir = out_dir / "latest_adapter"

    def _has_weights(d: Path) -> bool:
        return d.is_dir() and (
            (d / "adapter_model.safetensors").is_file() or (d / "adapter_model.bin").is_file()
        )

    if merge_source == "best":
        if _has_weights(best_dir):
            return best_dir, "best_adapter"
        if _has_weights(latest_dir):
            return latest_dir, "latest_adapter"
        return None, "in_memory_latest"

    if _has_weights(latest_dir):
        return latest_dir, "latest_adapter"
    return None, "in_memory_latest"


def _load_adapter_weights_into_peft_model(model: Any, adapter_dir: Path) -> None:
    """Load saved PEFT adapter weights in-place without allocating a second base model copy."""
    import torch
    from peft import set_peft_model_state_dict

    st_path = adapter_dir / "adapter_model.safetensors"
    if st_path.is_file():
        from safetensors.torch import load_file

        state_dict = load_file(str(st_path), device="cpu")
    else:
        state_dict = torch.load(adapter_dir / "adapter_model.bin", map_location="cpu", weights_only=True)
    set_peft_model_state_dict(model, state_dict)


def compute_resume_plan(
    saved_state: dict[str, Any],
    *,
    epochs: int,
    total_steps: int,
    steps_per_epoch: int,
) -> dict[str, Any]:
    """Compute exact resume epoch & micro-batch offset without re-running finished steps."""
    saved_epoch = int(saved_state.get("epoch", 0))
    saved_step = int(saved_state.get("global_step", 0))
    if saved_step >= total_steps or saved_epoch >= epochs:
        return {
            "already_finished": True,
            "start_epoch": epochs,
            "skip_mbs_in_start_epoch": 0,
        }

    epoch_finished = saved_state.get("epoch_finished")
    if epoch_finished is None:
        # Legacy checkpoint fallback: detect exact epoch boundary from global_step
        epoch_finished = steps_per_epoch > 0 and saved_step >= (saved_epoch + 1) * steps_per_epoch

    if bool(epoch_finished):
        next_epoch = saved_epoch + 1
        return {
            "already_finished": next_epoch >= epochs,
            "start_epoch": min(next_epoch, epochs),
            "skip_mbs_in_start_epoch": 0,
        }

    skip_mbs = max(0, int(saved_state.get("completed_mbs_in_epoch", 0)))
    return {
        "already_finished": False,
        "start_epoch": saved_epoch,
        "skip_mbs_in_start_epoch": skip_mbs,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Portable Colab/local B1/B2/B2+ LoRA trainer for PieDecision")
    p.add_argument(
        "--student",
        default="Qwen/Qwen3.5-4B",
        help="HF model ID: Qwen/Qwen3.5-0.8B (Tiny), Qwen/Qwen3.5-4B (Standard), or Qwen/Qwen3.5-9B (Pro)",
    )
    p.add_argument("--experiment", choices=["B1", "B2", "G"], default="B2", help="B2=b2/b2+ coupled JSD+EMD, B1=CE+KD, G=CE-only")
    p.add_argument("--train-jsonl", required=True, help="Train JSONL (v1_2/train_full_b2.jsonl, v1_3/train_full_b2_plus.jsonl, or joined JSONL)")
    p.add_argument("--dev-jsonl", required=True, help="Primary bilingual dev JSONL (1,200 samples)")
    p.add_argument("--extra-dev-jsonl", default="", help="Optional extended dev JSONL (v1_2/dev_ext.jsonl or v1_3/dev_ext_v13.jsonl)")
    p.add_argument("--teacher-parquet-dirs", default="", help="Comma-separated Parquet teacher shard dirs")
    p.add_argument("--output-dir", required=True, help="Output directory (e.g. Google Drive path)")
    p.add_argument("--merge-bf16-dir", default="", help="Optional path to save merged BF16 safetensors after training (non-4bit only)")
    p.add_argument(
        "--merge-source",
        choices=["best", "latest"],
        default="best",
        help="Which adapter checkpoint to merge into --merge-bf16-dir (default: best)",
    )
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--grad-accum-steps", type=int, default=16)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--eval-every-steps", type=int, default=100)
    p.add_argument("--max-train-samples", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--alpha-ce", type=float, default=0.5)
    p.add_argument("--valid-mass-weight", type=float, default=0.05)
    p.add_argument("--lambda-pair", type=float, default=0.25)
    p.add_argument("--lambda-emd", type=float, default=0.15)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--max-prompt-tokens", type=int, default=2048)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--ce-only", action="store_true", help="Alias for --experiment G")
    p.add_argument("--qlora-4bit", action="store_true", help="Enable 4-bit NF4 QLoRA (fits 9B on 24GB L4 / 4B on 16GB T4)")
    p.add_argument("--gradient-checkpointing", action="store_true", help="Save VRAM on T4/L4/A100-40GB GPUs")
    p.add_argument("--resume", action="store_true", help="Resume from output-dir/trainer_state.pt + latest_adapter")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    exp_code = "G" if args.ce_only else args.experiment.upper()
    use_b2 = exp_code == "B2"
    use_kd = exp_code in ("B1", "B2")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(
        f"[colab_train] exp={exp_code} student={args.student} device={device} "
        f"dtype={dtype} qlora_4bit={args.qlora_4bit} kernels={verify_qwen35_kernels()}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.student)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_id = int(tokenizer.pad_token_id)

    model = load_text_lm(args.student, dtype=dtype, qlora_4bit=args.qlora_4bit)
    if args.gradient_checkpointing and not args.qlora_4bit:
        model.gradient_checkpointing_enable()

    plan = resolve_lora_target_modules(
        (name for name, _ in model.named_modules()),
        include_mlp=True,
        exclude_substrings=("vision", "visual"),
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            target_modules=plan.matched_module_paths,
            task_type="CAUSAL_LM",
        ),
    )
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[colab_train] LoRA targets={plan.counts_by_group} trainable={trainable_params:,}", flush=True)

    train_samples, teacher_logp = load_samples_and_inline_teachers(Path(args.train_jsonl))
    if args.teacher_parquet_dirs:
        pq_teachers = load_teacher_parquet_dirs(args.teacher_parquet_dirs)
        teacher_logp.update(pq_teachers)
    if exp_code == "G":
        train_samples = [s for s in train_samples if s.gold_id is not None]
    if args.max_train_samples > 0:
        rng_sub = random.Random(args.seed)
        idxs = list(range(len(train_samples)))
        rng_sub.shuffle(idxs)
        train_samples = [train_samples[i] for i in idxs[: args.max_train_samples]]

    pair_links: list[tuple[str, str]] = []
    derived_partners = 0
    for s in train_samples:
        b2m = (s.metadata or {}).get("b2_pair")
        if not isinstance(b2m, dict):
            continue
        base_id = str(b2m["base_sample_id"])
        pair_links.append((base_id, s.sample_id))
        if s.sample_id not in teacher_logp and base_id in teacher_logp:
            derived = derive_partner_teacher_logp(
                teacher_logp[base_id],
                pair_kind=b2m["pair_kind"],
                event_mask=b2m.get("event_mask"),
                keep_indices=b2m.get("keep_indices"),
                merge_groups=b2m.get("merge_groups"),
            )
            teacher_logp[s.sample_id] = [float(x) for x in derived.tolist()]
            derived_partners += 1

    dev_samples, _ = load_samples_and_inline_teachers(Path(args.dev_jsonl))
    extra_dev_samples: list[DecisionSample] = []
    if args.extra_dev_jsonl:
        extra_dev_samples, _ = load_samples_and_inline_teachers(Path(args.extra_dev_jsonl))

    print(
        f"[colab_train] train={len(train_samples)} teacher_loaded={len(teacher_logp)} "
        f"pairs={len(pair_links)} derived_partners={derived_partners} "
        f"dev={len(dev_samples)} extra_dev={len(extra_dev_samples)}",
        flush=True,
    )

    code_map = {c: int(tokenizer.encode(c, add_special_tokens=False)[0]) for c in DEFAULT_CODES}

    def render_tokens(sample: DecisionSample, perm: int, shuffle_opts: bool) -> tuple[Any, VerifiedCodeTokens]:
        rp = render_prompt(
            sample.state,
            sample.question,
            permutation=perm,
            seed=args.seed,
            sample_id=sample.sample_id,
            shuffle_options=shuffle_opts,
        )
        try:
            prefix_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": rp.user_prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prefix_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": rp.user_prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        if prefix_text.endswith("\n"):
            prefix_ids = list(tokenizer.encode(prefix_text, add_special_tokens=False))
            tids = [code_map[c] for c in rp.codes_by_option]
            v = VerifiedCodeTokens(
                prefix_ids=prefix_ids[: args.max_prompt_tokens],
                code_to_token_id={c: code_map[c] for c in rp.codes_by_option},
                token_ids_by_option=tids,
            )
            return rp, v
        v = verify_option_code_tokens(
            prefix_text=prefix_text,
            codes_by_option=rp.codes_by_option,
            encode_fn=lambda txt: list(tokenizer.encode(txt, add_special_tokens=False)),
            max_prompt_tokens=args.max_prompt_tokens,
        )
        return rp, v

    cached_dev = [(s, *render_tokens(s, perm=0, shuffle_opts=True)) for s in dev_samples]
    dev_order = sorted(range(len(cached_dev)), key=lambda i: len(cached_dev[i][2].prefix_ids))
    cached_ext = [(s, *render_tokens(s, perm=0, shuffle_opts=True)) for s in extra_dev_samples]
    ext_order = sorted(range(len(cached_ext)), key=lambda i: len(cached_ext[i][2].prefix_ids))

    def _score_cached(cached: list[Any], order_idxs: list[int]) -> tuple[list[PredictionRecord], list[dict[str, Any]]]:
        model.eval()
        recs: list[PredictionRecord | None] = [None] * len(cached)
        rows: list[dict[str, Any] | None] = [None] * len(cached)
        with torch.inference_mode():
            for st in range(0, len(order_idxs), args.eval_batch_size):
                idxs = order_idxs[st : st + args.eval_batch_size]
                chunk = [cached[i] for i in idxs]
                mlen = max(len(v.prefix_ids) for _, _, v in chunk)
                inp = torch.tensor(
                    [v.prefix_ids + [pad_id] * (mlen - len(v.prefix_ids)) for _, _, v in chunk],
                    dtype=torch.long,
                    device=device,
                )
                am = torch.tensor(
                    [[1] * len(v.prefix_ids) + [0] * (mlen - len(v.prefix_ids)) for _, _, v in chunk],
                    dtype=torch.long,
                    device=device,
                )
                lpos = torch.tensor([len(v.prefix_ids) - 1 for _, _, v in chunk], dtype=torch.long, device=device)
                logits = _forward_last_real_logits(model, inp, am, lpos).float()
                lse = torch.logsumexp(logits, dim=-1)
                for r_i, (orig_i, (s, rp, v)) in enumerate(zip(idxs, chunk, strict=True)):
                    tids = torch.tensor(v.token_ids_by_option, dtype=torch.long, device=device)
                    ell = (logits[r_i, tids] - lse[r_i]).cpu().numpy()
                    vm = float(np.exp(np.logaddexp.reduce(ell)))
                    probs = softmax_from_logp(ell, 1.0)
                    lvals = [float(lv.value) for lv in s.question.levels] if s.question.type == "score" else None
                    recs[orig_i] = PredictionRecord(
                        sample_id=s.sample_id,
                        group_id=s.group_id,
                        schema_family=s.schema_family,
                        kind=s.question.type,
                        state_lang=s.state_lang,
                        option_ids=rp.canonical_option_ids,
                        probs=probs,
                        logp_canonical=ell,
                        gold_id=str(s.gold_id),
                        level_values=lvals,
                        valid_mass=vm,
                    )
                    rows[orig_i] = {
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
                        "level_values": lvals,
                        "valid_mass": vm,
                    }
        return [r for r in recs if r is not None], [r for r in rows if r is not None]

    def evaluate_all() -> tuple[dict[str, Any], dict[str, Any] | None, list[dict[str, Any]]]:
        final_recs, final_rows = _score_cached(cached_dev, dev_order)
        ev_all = compute_six_cell_nll(final_recs)
        ev_nov = compute_six_cell_nll([r for r in final_recs if r.schema_family in DEV_NOVEL_SCHEMA_FAMILIES])
        dev_m = {
            "six_cell_nll": round(ev_all.six_cell_nll, 4),
            "novel_nll": round(ev_nov.six_cell_nll, 4),
            "choice_acc": round(ev_all.choice_accuracy or 0.0, 4),
            "noul_brier": round(ev_all.noul_brier or 0.0, 4),
            "score_mae": round(ev_all.score_mae or 0.0, 4),
            "mean_valid_mass": round(float(np.mean([r.valid_mass for r in final_recs])), 5),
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
                    float(np.mean([1.0 if r.option_ids[int(np.argmax(r.probs))] == r.gold_id else 0.0 for r in ext_recs])),
                    4,
                ),
                "score_acc": round(
                    float(np.mean([1.0 if r.option_ids[int(np.argmax(r.probs))] == r.gold_id else 0.0 for r in sc_recs])),
                    4,
                )
                if sc_recs
                else None,
            }
        return dev_m, ext_m, final_rows

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )
    if use_b2 and pair_links:
        est_mbs = len(
            plan_paired_micro_batches(
                [s.sample_id for s in train_samples],
                pair_links,
                micro_batch_size=args.micro_batch_size,
                seed=args.seed,
            )
        )
        steps_per_ep = max(1, math.ceil(est_mbs / args.grad_accum_steps))
    else:
        steps_per_ep = max(1, math.ceil(len(train_samples) / (args.micro_batch_size * args.grad_accum_steps)))
    total_steps = steps_per_ep * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, int(total_steps * 0.05)), total_steps)

    start_epoch = 0
    skip_mbs_in_start_epoch = 0
    already_finished = False
    global_step = 0
    best_nll = float("inf")
    history: list[dict[str, Any]] = []
    ckpt_path = out_dir / "trainer_state.pt"
    if args.resume and ckpt_path.is_file():
        st = torch.load(ckpt_path, map_location=device)
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        global_step = int(st["global_step"])
        best_nll = float(st["best_nll"])
        if isinstance(st.get("history"), list):
            history = list(st["history"])
        plan_res = compute_resume_plan(
            st,
            epochs=args.epochs,
            total_steps=total_steps,
            steps_per_epoch=steps_per_ep,
        )
        already_finished = bool(plan_res["already_finished"])
        start_epoch = int(plan_res["start_epoch"])
        skip_mbs_in_start_epoch = int(plan_res["skip_mbs_in_start_epoch"])
        latest_dir = out_dir / "latest_adapter"
        if latest_dir.is_dir():
            _load_adapter_weights_into_peft_model(model, latest_dir)
        print(
            f"[colab_train] Resumed from step={global_step}/{total_steps} best_nll={best_nll:.5f} "
            f"(start_epoch={start_epoch}, skip_mbs={skip_mbs_in_start_epoch}, finished={already_finished})",
            flush=True,
        )

    sample_by_id = {s.sample_id: s for s in train_samples}

    if already_finished:
        print(
            f"[colab_train] Training already completed ({global_step}/{total_steps} steps); "
            f"skipping directly to merge/summary.",
            flush=True,
        )

    for epoch in range(start_epoch, args.epochs):
        if already_finished or global_step >= total_steps:
            break
        model.train()
        if use_b2 and pair_links:
            mb_ids = plan_paired_micro_batches(
                [s.sample_id for s in train_samples],
                pair_links,
                micro_batch_size=args.micro_batch_size,
                seed=args.seed + epoch,
            )
            epoch_batches = [[sample_by_id[sid] for sid in b] for b in mb_ids]
        else:
            order = list(range(len(train_samples)))
            random.Random(args.seed + epoch).shuffle(order)
            epoch_batches = [
                [train_samples[i] for i in order[st : st + args.micro_batch_size]]
                for st in range(0, len(order), args.micro_batch_size)
            ]

        optimizer.zero_grad(set_to_none=True)
        total_mbs = len(epoch_batches)
        skip_mbs = skip_mbs_in_start_epoch if epoch == start_epoch else 0
        win_loss = win_kd = win_ce = win_pair = win_emd = win_vm = 0.0
        win_pairs = win_mbs_cnt = 0

        for mb_pos, chunk in enumerate(epoch_batches):
            if mb_pos < skip_mbs:
                continue
            if global_step >= total_steps:
                break
            win_start = (mb_pos // args.grad_accum_steps) * args.grad_accum_steps
            win_mbs = min(args.grad_accum_steps, total_mbs - win_start)
            prefixes: list[list[int]] = []
            d_items: list[DistillBatchItem] = []
            is_score_flags: list[bool] = []
            pos_in_mb: dict[str, int] = {}

            for local_i, s in enumerate(chunk):
                pos_in_mb[s.sample_id] = local_i
                b2m = (s.metadata or {}).get("b2_pair")
                perm_off = (
                    int(b2m.get("permutation_offset", 1))
                    if isinstance(b2m, dict) and b2m.get("pair_kind") == "permutation_equivariant"
                    else 0
                )
                rp, v = render_tokens(s, perm=epoch + perm_off, shuffle_opts=True)
                prefixes.append(v.prefix_ids)
                gold_idx = rp.canonical_option_ids.index(s.gold_id) if s.gold_id else None
                t_lp = teacher_logp.get(s.sample_id) if use_kd else None
                d_items.append(
                    DistillBatchItem(
                        sample_id=s.sample_id,
                        code_token_ids=v.token_ids_by_option,
                        teacher_logp_vocab=t_lp,
                        gold_index=gold_idx,
                        is_score=(s.question.type == "score"),
                    )
                )
                is_score_flags.append(s.question.type == "score")

            coupled_specs = build_coupled_pair_specs(chunk, pos_in_mb) if use_b2 else []
            mlen = max(len(p) for p in prefixes)
            inp = torch.tensor([p + [pad_id] * (mlen - len(p)) for p in prefixes], dtype=torch.long, device=device)
            am = torch.tensor([[1] * len(p) + [0] * (mlen - len(p)) for p in prefixes], dtype=torch.long, device=device)
            lpos = torch.tensor([len(p) - 1 for p in prefixes], dtype=torch.long, device=device)
            arrs = build_padded_batch_arrays(d_items)

            last_logits = _forward_last_real_logits(model, inp, am, lpos)
            if use_b2:
                loss_dict = compute_b2_coupled_loss_torch(
                    last_logits,
                    torch.tensor(arrs["code_token_ids"], dtype=torch.long, device=device),
                    torch.tensor(arrs["mask"], dtype=torch.bool, device=device),
                    teacher_logp_vocab=torch.tensor(arrs["teacher_logp_vocab"], dtype=torch.float32, device=device),
                    has_teacher=torch.tensor(arrs["has_teacher"], dtype=torch.bool, device=device),
                    gold_indices=torch.tensor(arrs["gold_indices"], dtype=torch.long, device=device),
                    coupled_pairs=coupled_specs,
                    is_score=torch.tensor(is_score_flags, dtype=torch.bool, device=device),
                    temperature=args.temperature,
                    alpha_ce=args.alpha_ce,
                    valid_mass_weight=args.valid_mass_weight,
                    lambda_pair=args.lambda_pair,
                    lambda_emd=args.lambda_emd,
                )
            else:
                loss_dict = compute_b1_distillation_loss_torch(
                    last_logits,
                    torch.tensor(arrs["code_token_ids"], dtype=torch.long, device=device),
                    torch.tensor(arrs["mask"], dtype=torch.bool, device=device),
                    teacher_logp_vocab=torch.tensor(arrs["teacher_logp_vocab"], dtype=torch.float32, device=device),
                    has_teacher=torch.tensor(arrs["has_teacher"], dtype=torch.bool, device=device),
                    gold_indices=torch.tensor(arrs["gold_indices"], dtype=torch.long, device=device),
                    temperature=args.temperature,
                    alpha_ce=args.alpha_ce,
                    valid_mass_weight=args.valid_mass_weight,
                )
            if not bool(torch.isfinite(loss_dict["loss"]).item()):
                raise RuntimeError(f"Non-finite loss at epoch={epoch} step={global_step} mb_pos={mb_pos}")

            (loss_dict["loss"] / win_mbs).backward()
            win_loss += float(loss_dict["loss"].item())
            win_kd += float(loss_dict["kd_mean"].item())
            win_ce += float(loss_dict["ce_mean"].item())
            win_pair += float(loss_dict["pair_loss_mean"].item()) if use_b2 else 0.0
            win_emd += float(loss_dict["emd_loss_mean"].item()) if use_b2 else 0.0
            win_vm += float(loss_dict["valid_mass_mean"].item())
            win_pairs += len(coupled_specs)
            win_mbs_cnt += 1

            mb_idx = mb_pos + 1
            if (mb_idx % args.grad_accum_steps == 0) or (mb_idx == total_mbs):
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                if not math.isfinite(gnorm):
                    raise RuntimeError(f"Non-finite grad_norm={gnorm} at epoch={epoch} step={global_step}")
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                d = max(1, win_mbs_cnt)
                s_loss, s_kd, s_ce = win_loss / d, win_kd / d, win_ce / d
                s_pair, s_emd, s_vm = win_pair / d, win_emd / d, win_vm / d
                s_pairs = win_pairs
                win_loss = win_kd = win_ce = win_pair = win_emd = win_vm = 0.0
                win_pairs = win_mbs_cnt = 0

                if global_step in (1, 5, 20, 50) or global_step % 25 == 0:
                    print(
                        f"[step {global_step}/{total_steps}] loss={s_loss:.4f} kd={s_kd:.4f} ce={s_ce:.4f} "
                        f"pair={s_pair:.4f} (n={s_pairs}) emd={s_emd:.4f} vm={s_vm:.4f} gnorm={gnorm:.3f}",
                        flush=True,
                    )

                if global_step % args.eval_every_steps == 0 or (mb_idx == total_mbs):
                    dev_m, ext_m, pred_rows = evaluate_all()
                    model.train()
                    sel_nll = (
                        0.5 * float(dev_m["six_cell_nll"]) + 0.5 * float(ext_m["mean_nll"])
                        if ext_m is not None
                        else float(dev_m["six_cell_nll"])
                    )
                    rec = {
                        "epoch": epoch,
                        "step": global_step,
                        "loss": round(s_loss, 4),
                        "pair_loss": round(s_pair, 4),
                        "emd_loss": round(s_emd, 4),
                        "selection_nll": round(sel_nll, 5),
                        "dev": dev_m,
                        "dev_ext": ext_m,
                    }
                    history.append(rec)
                    print(f"[eval step {global_step}/{total_steps}] {json.dumps(rec)}", flush=True)
                    model.save_pretrained(str(out_dir / "latest_adapter"))
                    if sel_nll < best_nll:
                        best_nll = sel_nll
                        model.save_pretrained(str(out_dir / "best_adapter"))
                        with (out_dir / "best_dev_predictions.jsonl").open("w", encoding="utf-8") as fh:
                            for row in pred_rows:
                                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    torch.save(
                        {
                            "epoch": epoch,
                            "global_step": global_step,
                            "total_steps": total_steps,
                            "completed_mbs_in_epoch": mb_idx,
                            "epoch_finished": mb_idx >= total_mbs,
                            "best_nll": best_nll,
                            "history": history,
                            "optimizer": optimizer.state_dict(),
                            "scheduler": scheduler.state_dict(),
                        },
                        ckpt_path,
                    )

    merged_source = "none"
    if args.merge_bf16_dir:
        if args.qlora_4bit:
            print("[colab_train] Skipping inline merge under --qlora-4bit (reload base in BF16 to merge cleanly).")
        else:
            src_dir, merged_source = resolve_merge_adapter_dir(out_dir, merge_source=args.merge_source)
            if src_dir is not None:
                print(f"[colab_train] Loading {merged_source} weights from {src_dir} before merge...", flush=True)
                _load_adapter_weights_into_peft_model(model, src_dir)
            m_dir = Path(args.merge_bf16_dir)
            m_dir.mkdir(parents=True, exist_ok=True)
            print(f"[colab_train] Merging {merged_source} into BF16 at {m_dir}...", flush=True)
            merged = model.merge_and_unload()
            merged.save_pretrained(str(m_dir), safe_serialization=True)
            tokenizer.save_pretrained(str(m_dir))

    summary = {
        "experiment": exp_code,
        "student": args.student,
        "train_jsonl": args.train_jsonl,
        "qlora_4bit": args.qlora_4bit,
        "merged_source": merged_source,
        "best_selection_nll": best_nll,
        "global_steps": global_step,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "history": history,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("DONE:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
