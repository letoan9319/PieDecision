"""Standalone Google Colab / local GPU LoRA distillation trainer using exported Qwen3.8-27B JSONL.

Usage on Google Colab (after `pip install -e . peft accelerate transformers torch`):
    python scripts/colab_train_student.py \
        --student Qwen/Qwen3.5-4B \
        --train-jsonl data/exports/qwen38_colab_ready/v1_train_7k_gold_with_qwen38.jsonl \
        --dev-jsonl data/exports/qwen38_colab_ready/dev_1200_with_qwen38.jsonl \
        --output-dir /content/drive/MyDrive/piedecision_runs/standard_4b \
        --epochs 2 --micro-batch-size 4 --grad-accum-steps 16 --gradient-checkpointing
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
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from piedecision.dataset_v1 import DEV_NOVEL_SCHEMA_FAMILIES
from piedecision.distill import (
    DistillBatchItem,
    build_padded_batch_arrays,
    compute_b1_distillation_loss_torch,
    resolve_lora_target_modules,
    verify_qwen35_kernels,
)
from piedecision.evaluate import PredictionRecord, compute_six_cell_nll
from piedecision.prompts import (
    DEFAULT_CODES,
    VerifiedCodeTokens,
    render_prompt,
    verify_option_code_tokens,
)
from piedecision.schema import DecisionSample
from piedecision.scoring import softmax_from_logp


def load_joined_jsonl(path: Path) -> list[tuple[DecisionSample, list[float] | None]]:
    """Load exported JSONL rows containing DecisionSample fields plus optional `teacher` dict."""
    items: list[tuple[DecisionSample, list[float] | None]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            raw = json.loads(line)
            teacher = raw.pop("teacher", None)
            sample = DecisionSample.model_validate(raw)
            t_logp = teacher["teacher_logp_vocab"] if isinstance(teacher, dict) else None
            items.append((sample, t_logp))
    return items


def load_text_lm(model_name: str, dtype: torch.dtype) -> Any:
    try:
        from transformers import Qwen3_5ForCausalLM

        return Qwen3_5ForCausalLM.from_pretrained(model_name, dtype=dtype, device_map="auto")
    except Exception:
        return AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, device_map="auto")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Colab/local B1 LoRA distillation trainer for PieDecision")
    p.add_argument("--student", default="Qwen/Qwen3.5-4B", help="HF model ID (Qwen/Qwen3.5-4B or Qwen/Qwen3.5-0.8B)")
    p.add_argument("--train-jsonl", required=True, help="Exported train JSONL with Qwen3.8 teacher labels")
    p.add_argument("--dev-jsonl", required=True, help="Exported dev JSONL (1,200 samples)")
    p.add_argument("--output-dir", required=True, help="Output directory (e.g. Google Drive path)")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--grad-accum-steps", type=int, default=16)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--eval-every-steps", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--alpha-ce", type=float, default=0.5)
    p.add_argument("--valid-mass-weight", type=float, default=0.05)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--max-prompt-tokens", type=int, default=2048)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--ce-only", action="store_true", help="Disable KD (baseline G)")
    p.add_argument("--gradient-checkpointing", action="store_true", help="Save VRAM on T4/L4 GPUs")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"[colab_train] device={device} dtype={dtype} kernels={verify_qwen35_kernels()}")

    tokenizer = AutoTokenizer.from_pretrained(args.student)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_id = int(tokenizer.pad_token_id)

    model = load_text_lm(args.student, dtype=dtype)
    if args.gradient_checkpointing:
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
    print(f"[colab_train] LoRA targets={plan.counts_by_group}")

    train_items = load_joined_jsonl(Path(args.train_jsonl))
    dev_items = load_joined_jsonl(Path(args.dev_jsonl))
    print(f"[colab_train] loaded train={len(train_items)} dev={len(dev_items)}")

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
        prefix_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": rp.user_prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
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

    cached_dev = [(s, *render_tokens(s, perm=0, shuffle_opts=True)) for s, _ in dev_items]
    dev_order = sorted(range(len(cached_dev)), key=lambda i: len(cached_dev[i][2].prefix_ids))

    def evaluate_dev() -> tuple[dict[str, Any], list[dict[str, Any]]]:
        model.eval()
        recs: list[PredictionRecord | None] = [None] * len(cached_dev)
        rows: list[dict[str, Any] | None] = [None] * len(cached_dev)
        with torch.inference_mode():
            for st in range(0, len(dev_order), args.eval_batch_size):
                idxs = dev_order[st : st + args.eval_batch_size]
                chunk = [cached_dev[i] for i in idxs]
                mlen = max(len(v.prefix_ids) for _, _, v in chunk)
                inp = torch.tensor(
                    [[pad_id] * (mlen - len(v.prefix_ids)) + v.prefix_ids for _, _, v in chunk],
                    dtype=torch.long,
                    device=device,
                )
                am = torch.tensor(
                    [[0] * (mlen - len(v.prefix_ids)) + [1] * len(v.prefix_ids) for _, _, v in chunk],
                    dtype=torch.long,
                    device=device,
                )
                out = model(input_ids=inp, attention_mask=am, use_cache=False, logits_to_keep=1)
                logits = out.logits[:, -1, :].float()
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
        final_recs = [r for r in recs if r is not None]
        final_rows = [r for r in rows if r is not None]
        ev_all = compute_six_cell_nll(final_recs)
        ev_nov = compute_six_cell_nll([r for r in final_recs if r.schema_family in DEV_NOVEL_SCHEMA_FAMILIES])
        return {
            "six_cell_nll": round(ev_all.six_cell_nll, 4),
            "novel_nll": round(ev_nov.six_cell_nll, 4),
            "choice_acc": round(ev_all.choice_accuracy or 0.0, 4),
            "novel_choice_acc": round(ev_nov.choice_accuracy or 0.0, 4),
            "noul_brier": round(ev_all.noul_brier or 0.0, 4),
            "novel_noul_brier": round(ev_nov.noul_brier or 0.0, 4),
            "score_mae": round(ev_all.score_mae or 0.0, 4),
        }, final_rows

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )
    steps_per_ep = max(1, math.ceil(len(train_items) / (args.micro_batch_size * args.grad_accum_steps)))
    total_steps = steps_per_ep * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, int(total_steps * 0.05)), total_steps)

    global_step = 0
    best_nll = float("inf")
    history: list[dict[str, Any]] = []

    for epoch in range(args.epochs):
        model.train()
        order = list(range(len(train_items)))
        random.Random(args.seed + epoch).shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        total_mbs = math.ceil(len(order) / args.micro_batch_size)

        for mb_pos, mb_start in enumerate(range(0, len(order), args.micro_batch_size)):
            chunk = [train_items[i] for i in order[mb_start : mb_start + args.micro_batch_size]]
            win_start = (mb_pos // args.grad_accum_steps) * args.grad_accum_steps
            win_mbs = min(args.grad_accum_steps, total_mbs - win_start)
            prefixes: list[list[int]] = []
            d_items: list[DistillBatchItem] = []

            for s, t_lp in chunk:
                rp, v = render_tokens(s, perm=epoch, shuffle_opts=True)
                prefixes.append(v.prefix_ids)
                gold_idx = rp.canonical_option_ids.index(s.gold_id) if s.gold_id else None
                d_items.append(
                    DistillBatchItem(
                        sample_id=s.sample_id,
                        code_token_ids=v.token_ids_by_option,
                        teacher_logp_vocab=None if args.ce_only else t_lp,
                        gold_index=gold_idx,
                    )
                )

            mlen = max(len(p) for p in prefixes)
            inp = torch.tensor([[pad_id] * (mlen - len(p)) + p for p in prefixes], dtype=torch.long, device=device)
            am = torch.tensor([[0] * (mlen - len(p)) + [1] * len(p) for p in prefixes], dtype=torch.long, device=device)
            arrs = build_padded_batch_arrays(d_items)

            out = model(input_ids=inp, attention_mask=am, use_cache=False, logits_to_keep=1)
            loss_dict = compute_b1_distillation_loss_torch(
                out.logits[:, -1, :],
                torch.tensor(arrs["code_token_ids"], dtype=torch.long, device=device),
                torch.tensor(arrs["mask"], dtype=torch.bool, device=device),
                teacher_logp_vocab=torch.tensor(arrs["teacher_logp_vocab"], dtype=torch.float32, device=device),
                has_teacher=torch.tensor(arrs["has_teacher"], dtype=torch.bool, device=device),
                gold_indices=torch.tensor(arrs["gold_indices"], dtype=torch.long, device=device),
                temperature=args.temperature,
                alpha_ce=args.alpha_ce,
                valid_mass_weight=args.valid_mass_weight,
            )
            (loss_dict["loss"] / win_mbs).backward()

            if ((mb_pos + 1) % args.grad_accum_steps == 0) or ((mb_pos + 1) == total_mbs):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % args.eval_every_steps == 0 or (mb_start + args.micro_batch_size >= len(order)):
                    dev_m, pred_rows = evaluate_dev()
                    model.train()
                    rec = {"epoch": epoch, "step": global_step, "loss": round(float(loss_dict["loss"].item()), 4), "dev": dev_m}
                    history.append(rec)
                    print(f"[step {global_step}/{total_steps}] {json.dumps(rec)}")
                    model.save_pretrained(str(out_dir / "latest_adapter"))
                    if dev_m["six_cell_nll"] < best_nll:
                        best_nll = dev_m["six_cell_nll"]
                        model.save_pretrained(str(out_dir / "best_adapter"))
                        with (out_dir / "best_dev_predictions.jsonl").open("w", encoding="utf-8") as fh:
                            for row in pred_rows:
                                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "student": args.student,
        "train_jsonl": args.train_jsonl,
        "best_dev_six_cell_nll": best_nll,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "history": history,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("DONE:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
