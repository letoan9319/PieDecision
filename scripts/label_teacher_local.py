"""Standalone portable teacher labeler for Google Colab / RunPod / Vast.ai / local CUDA GPUs.

Supports:
1. `--mode fast`: 1-pass no-thinking exact option logprobs (`enable_thinking=False`).
2. `--mode thinking_marginal`: System-2 -> System-1 Reasoning-Marginal distillation
   (*One Model, Two Speeds*, arXiv Dec 2026) — samples K thinking chains (`enable_thinking=True`)
   stopping at `</think>`, scores full-vocab option logprobs immediately after `</think>\\n`,
   and averages probabilities across chains into calibrated soft TeacherLabelRow Parquet shards.

Hardware guide:
- `--backend vllm` (BF16 on A100 80GB / H100; or FP8/AWQ on L40S / A100 40GB)
- `--backend transformers --load-in-4bit` (fits Qwen/Qwen3.8-27B on 24GB L4 / RTX 3090 / 4090!)

Atomic shard resume: interrupts on Colab timeouts safely resume from the last completed shard.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from piedecision.data import (
    load_dataset_jsonl,
    read_teacher_shard,
    write_teacher_shard_atomic,
)
from piedecision.prompts import DEFAULT_CODES, render_prompt, verify_option_code_tokens
from piedecision.schema import DecisionSample, TeacherLabelRow
from piedecision.scoring import depermute_logprobs, softmax_from_logp, valid_mass_from_logp


def aggregate_thinking_rollout_logprobs(
    logp_rollouts: list[np.ndarray],
    *,
    eps: float = 1e-12,
) -> tuple[np.ndarray, float]:
    """Average canonical option probability distributions across K System-2 reasoning rollouts."""
    if not logp_rollouts:
        raise ValueError("logp_rollouts must be non-empty")
    probs_list = [softmax_from_logp(lp, temperature=1.0) for lp in logp_rollouts]
    avg_p = np.mean(np.stack(probs_list, axis=0), axis=0)
    avg_p = np.clip(avg_p, eps, 1.0)
    avg_p = avg_p / float(np.sum(avg_p))
    mean_vm = float(np.mean([valid_mass_from_logp(lp) for lp in logp_rollouts]))
    # Store normalized log-probabilities scaled by mean_vm so valid_mass_from_logp preserves mean_vm
    scale_vm = max(min(mean_vm, 1.0), eps)
    logp_out = np.log(avg_p * scale_vm).astype(np.float32)
    return logp_out, mean_vm


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Portable Qwen3.8-27B teacher labeler (fast 1-pass or System-2 thinking marginals)"
    )
    p.add_argument("--teacher", default="Qwen/Qwen3.8-27B", help="HF model ID or local path")
    p.add_argument("--input-jsonl", required=True, help="Dataset JSONL (e.g. v1_3/train_base_v13_new.jsonl)")
    p.add_argument("--output-dir", required=True, help="Output dir for atomic shard_XXXXX.parquet files")
    p.add_argument("--mode", choices=["fast", "thinking_marginal"], default="thinking_marginal")
    p.add_argument("--backend", choices=["vllm", "transformers"], default="vllm")
    p.add_argument("--load-in-4bit", action="store_true", help="4-bit NF4 load (transformers backend, fits 24GB GPU)")
    p.add_argument("--quantization", default="", help="Optional vLLM quantization (e.g. fp8, awq, bitsandbytes)")
    p.add_argument("--rollouts", type=int, default=4, help="System-2 thinking rollouts per sample")
    p.add_argument("--think-temperature", type=float, default=0.6)
    p.add_argument("--think-top-p", type=float, default=0.95)
    p.add_argument("--max-thinking-tokens", type=int, default=384)
    p.add_argument("--permutations", type=int, default=1, help="Option permutations per sample (fast mode)")
    p.add_argument("--max-model-len", type=int, default=3072)
    p.add_argument("--max-num-seqs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--shard-size", type=int, default=100)
    p.add_argument("--max-samples", type=int, default=0, help="Limit samples for smoke test (0=all)")
    p.add_argument("--thinking-only", action="store_true", help="Only label rows with metadata.teacher_mode=='thinking_marginal'")
    p.add_argument("--seed", type=int, default=17)
    return p.parse_args()


def _load_completed_ids(out_dir: Path) -> tuple[set[str], int]:
    done: set[str] = set()
    shards = sorted(out_dir.glob("shard_*.parquet"))
    for pq_path in shards:
        for row in read_teacher_shard(pq_path):
            done.add(row.sample_id)
    next_idx = len(shards)
    return done, next_idx


def _render_prefix(tokenizer: Any, user_prompt: str, *, enable_thinking: bool) -> str:
    try:
        return str(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": user_prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        )
    except TypeError:
        return str(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": user_prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        )


def _ensure_closed_think(prefix_with_think: str, generated_thought: str) -> str:
    txt = generated_thought
    if "</think>" in txt:
        txt = txt.split("</think>", 1)[0]
    return prefix_with_think + txt.rstrip() + "\n</think>\n"


def _run_vllm_backend(
    args: argparse.Namespace,
    samples: list[DecisionSample],
    tokenizer: Any,
    out_dir: Path,
    start_shard_idx: int,
) -> dict[str, Any]:
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    vllm_kwargs: dict[str, Any] = {
        "dtype": "bfloat16",
        "max_model_len": int(args.max_model_len),
        "max_num_seqs": int(args.max_num_seqs),
        "enable_prefix_caching": True,
        "logprobs_mode": "raw_logprobs",
    }
    if args.quantization:
        vllm_kwargs["quantization"] = args.quantization
    try:
        llm = LLM(model=args.teacher, language_model_only=True, **vllm_kwargs)
    except TypeError:
        llm = LLM(model=args.teacher, **vllm_kwargs)

    encode_fn = lambda txt: list(tokenizer.encode(txt, add_special_tokens=False))  # noqa: E731
    code_map = {c: encode_fn(c)[0] for c in DEFAULT_CODES}
    shard_idx = start_shard_idx
    total_written = 0
    low_vm_count = 0

    for sh_start in range(0, len(samples), args.shard_size):
        chunk = samples[sh_start : sh_start + args.shard_size]
        rows_out: list[TeacherLabelRow] = []

        if args.mode == "fast":
            prompts_tok: list[Any] = []
            params_list: list[Any] = []
            meta_items: list[tuple[DecisionSample, int, Any, list[int]]] = []
            for s in chunk:
                for perm in range(args.permutations):
                    rp = render_prompt(s.state, s.question, permutation=perm, seed=args.seed, sample_id=s.sample_id)
                    prefix_txt = _render_prefix(tokenizer, rp.user_prompt, enable_thinking=False)
                    if prefix_txt.endswith("\n"):
                        pids = encode_fn(prefix_txt)
                        tids = [code_map[c] for c in rp.codes_by_option]
                    else:
                        v = verify_option_code_tokens(prefix_txt, rp.codes_by_option, encode_fn)
                        pids, tids = v.prefix_ids, v.token_ids_by_option
                    prompts_tok.append(TokensPrompt(prompt_token_ids=pids))
                    params_list.append(SamplingParams(max_tokens=1, temperature=0.0, logprob_token_ids=tids))
                    meta_items.append((s, perm, rp, tids))

            outputs = llm.generate(prompts_tok, sampling_params=params_list, use_tqdm=True)
            for (s, perm, rp, tids), out in zip(meta_items, outputs, strict=True):
                step0 = out.outputs[0].logprobs[0]
                raw_map = {int(tid): float(obj.logprob) for tid, obj in step0.items()}
                lp = depermute_logprobs(raw_map, tids)
                vm = valid_mass_from_logp(lp)
                if vm < 0.80:
                    low_vm_count += 1
                rows_out.append(
                    TeacherLabelRow(
                        sample_id=s.sample_id,
                        group_id=s.group_id,
                        split=s.split,
                        schema_family=s.schema_family,
                        kind=s.question.type,
                        teacher_model=args.teacher,
                        teacher_revision="local",
                        permutation=perm,
                        canonical_option_ids=rp.canonical_option_ids,
                        codes_by_option=rp.codes_by_option,
                        logp_vocab=[float(x) for x in lp.tolist()],
                        valid_mass=vm,
                        prompt_tokens=len(out.prompt_token_ids),
                    )
                )
        else:
            # System-2 Thinking Marginals: Stage 1 sample K thinking chains -> Stage 2 exact option logprobs
            rp_list = [
                render_prompt(s.state, s.question, permutation=0, seed=args.seed, sample_id=s.sample_id)
                for s in chunk
            ]
            think_prefixes = [_render_prefix(tokenizer, rp.user_prompt, enable_thinking=True) for rp in rp_list]
            think_params = SamplingParams(
                n=int(args.rollouts),
                temperature=float(args.think_temperature),
                top_p=float(args.think_top_p),
                max_tokens=int(args.max_thinking_tokens),
                stop=["</think>"],
            )
            think_outs = llm.generate(think_prefixes, sampling_params=think_params, use_tqdm=True)

            score_prompts: list[Any] = []
            score_params: list[Any] = []
            score_map: list[tuple[int, list[int]]] = []
            for idx_s, (rp, pref, t_out) in enumerate(zip(rp_list, think_prefixes, think_outs, strict=True)):
                tids = [code_map[c] for c in rp.codes_by_option]
                for cand in t_out.outputs:
                    closed = _ensure_closed_think(pref, cand.text)
                    pids = encode_fn(closed)
                    if len(pids) >= args.max_model_len:
                        pids = pids[: args.max_model_len - 1]
                    score_prompts.append(TokensPrompt(prompt_token_ids=pids))
                    score_params.append(SamplingParams(max_tokens=1, temperature=0.0, logprob_token_ids=tids))
                    score_map.append((idx_s, tids))

            score_outs = llm.generate(score_prompts, sampling_params=score_params, use_tqdm=True)
            rollouts_by_sample: list[list[np.ndarray]] = [[] for _ in chunk]
            prompt_toks_by_sample: list[int] = [0 for _ in chunk]
            for (idx_s, tids), s_out in zip(score_map, score_outs, strict=True):
                step0 = s_out.outputs[0].logprobs[0]
                raw_map = {int(tid): float(obj.logprob) for tid, obj in step0.items()}
                rollouts_by_sample[idx_s].append(depermute_logprobs(raw_map, tids))
                prompt_toks_by_sample[idx_s] = max(prompt_toks_by_sample[idx_s], len(s_out.prompt_token_ids))

            for idx_s, (s, rp) in enumerate(zip(chunk, rp_list, strict=True)):
                agg_lp, mean_vm = aggregate_thinking_rollout_logprobs(rollouts_by_sample[idx_s])
                if mean_vm < 0.80:
                    low_vm_count += 1
                rows_out.append(
                    TeacherLabelRow(
                        sample_id=s.sample_id,
                        group_id=s.group_id,
                        split=s.split,
                        schema_family=s.schema_family,
                        kind=s.question.type,
                        teacher_model=f"{args.teacher}#thinking_marginal_k{args.rollouts}",
                        teacher_revision="local",
                        permutation=0,
                        canonical_option_ids=rp.canonical_option_ids,
                        codes_by_option=rp.codes_by_option,
                        logp_vocab=[float(x) for x in agg_lp.tolist()],
                        valid_mass=mean_vm,
                        prompt_tokens=prompt_toks_by_sample[idx_s],
                    )
                )

        shard_path = out_dir / f"shard_{shard_idx:05d}.parquet"
        write_teacher_shard_atomic(rows_out, shard_path)
        total_written += len(rows_out)
        shard_idx += 1
        print(f"[label_local] wrote {shard_path.name} ({total_written} rows total, low_vm={low_vm_count})", flush=True)

    return {"written_rows": total_written, "shards": shard_idx, "low_vm_count": low_vm_count}


def _run_transformers_backend(
    args: argparse.Namespace,
    samples: list[DecisionSample],
    tokenizer: Any,
    out_dir: Path,
    start_shard_idx: int,
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM

    load_kwargs: dict[str, Any] = {"device_map": "auto"}
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        load_kwargs["dtype"] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    try:
        from transformers import Qwen3_5ForCausalLM

        model = Qwen3_5ForCausalLM.from_pretrained(args.teacher, use_kernels=False, **load_kwargs)
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(args.teacher, **load_kwargs)
    model.eval()
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_id = int(tokenizer.pad_token_id)

    encode_fn = lambda txt: list(tokenizer.encode(txt, add_special_tokens=False))  # noqa: E731
    code_map = {c: encode_fn(c)[0] for c in DEFAULT_CODES}
    device = next(model.parameters()).device

    def _score_logprobs_batch(pids_list: list[list[int]], tids_list: list[list[int]]) -> list[np.ndarray]:
        out_lps: list[np.ndarray] = []
        backbone = getattr(model, "model", None)
        lm_head = getattr(model, "lm_head", None)
        with torch.inference_mode():
            for st in range(0, len(pids_list), args.batch_size):
                sub_p = pids_list[st : st + args.batch_size]
                sub_t = tids_list[st : st + args.batch_size]
                mlen = max(len(p) for p in sub_p)
                inp = torch.tensor([p + [pad_id] * (mlen - len(p)) for p in sub_p], dtype=torch.long, device=device)
                am = torch.tensor([[1] * len(p) + [0] * (mlen - len(p)) for p in sub_p], dtype=torch.long, device=device)
                lpos = torch.tensor([len(p) - 1 for p in sub_p], dtype=torch.long, device=device)
                b_idx = torch.arange(len(sub_p), device=device)
                if backbone is not None and lm_head is not None:
                    h = backbone(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state
                    logits = lm_head(h[b_idx, lpos, :]).float()
                else:
                    logits = model(input_ids=inp, attention_mask=am, use_cache=False).logits[b_idx, lpos, :].float()
                lse = torch.logsumexp(logits, dim=-1)
                for row_i, tids in enumerate(sub_t):
                    t_t = torch.tensor(tids, dtype=torch.long, device=device)
                    ell = (logits[row_i, t_t] - lse[row_i]).cpu().numpy().astype(np.float32)
                    out_lps.append(ell)
        return out_lps

    shard_idx = start_shard_idx
    total_written = 0
    low_vm_count = 0

    for sh_start in range(0, len(samples), args.shard_size):
        chunk = samples[sh_start : sh_start + args.shard_size]
        rows_out: list[TeacherLabelRow] = []

        if args.mode == "fast":
            pids_list: list[list[int]] = []
            tids_list: list[list[int]] = []
            meta_items: list[tuple[DecisionSample, int, Any]] = []
            for s in chunk:
                for perm in range(args.permutations):
                    rp = render_prompt(s.state, s.question, permutation=perm, seed=args.seed, sample_id=s.sample_id)
                    pref = _render_prefix(tokenizer, rp.user_prompt, enable_thinking=False)
                    pids = encode_fn(pref)
                    tids = [code_map[c] for c in rp.codes_by_option]
                    pids_list.append(pids)
                    tids_list.append(tids)
                    meta_items.append((s, perm, rp))
            lps = _score_logprobs_batch(pids_list, tids_list)
            for (s, perm, rp), pids, lp in zip(meta_items, pids_list, lps, strict=True):
                vm = valid_mass_from_logp(lp)
                if vm < 0.80:
                    low_vm_count += 1
                rows_out.append(
                    TeacherLabelRow(
                        sample_id=s.sample_id,
                        group_id=s.group_id,
                        split=s.split,
                        schema_family=s.schema_family,
                        kind=s.question.type,
                        teacher_model=args.teacher,
                        teacher_revision="local",
                        permutation=perm,
                        canonical_option_ids=rp.canonical_option_ids,
                        codes_by_option=rp.codes_by_option,
                        logp_vocab=[float(x) for x in lp.tolist()],
                        valid_mass=vm,
                        prompt_tokens=len(pids),
                    )
                )
        else:
            stop_ids = tokenizer.encode("</think>", add_special_tokens=False)
            eos_list = [tokenizer.eos_token_id] + ([stop_ids[-1]] if stop_ids else [])
            for s in chunk:
                rp = render_prompt(s.state, s.question, permutation=0, seed=args.seed, sample_id=s.sample_id)
                pref = _render_prefix(tokenizer, rp.user_prompt, enable_thinking=True)
                pref_ids = encode_fn(pref)
                tids = [code_map[c] for c in rp.codes_by_option]
                inp = torch.tensor([pref_ids], dtype=torch.long, device=device)
                am = torch.ones_like(inp)
                with torch.inference_mode():
                    gen = model.generate(
                        input_ids=inp,
                        attention_mask=am,
                        do_sample=True,
                        temperature=float(args.think_temperature),
                        top_p=float(args.think_top_p),
                        max_new_tokens=int(args.max_thinking_tokens),
                        num_return_sequences=int(args.rollouts),
                        eos_token_id=eos_list,
                        pad_token_id=pad_id,
                    )
                closed_pids = []
                for row_g in gen:
                    thought_txt = tokenizer.decode(row_g[len(pref_ids) :], skip_special_tokens=False)
                    closed = _ensure_closed_think(pref, thought_txt)
                    closed_pids.append(encode_fn(closed)[: args.max_model_len - 1])
                roll_lps = _score_logprobs_batch(closed_pids, [tids] * len(closed_pids))
                agg_lp, mean_vm = aggregate_thinking_rollout_logprobs(roll_lps)
                if mean_vm < 0.80:
                    low_vm_count += 1
                rows_out.append(
                    TeacherLabelRow(
                        sample_id=s.sample_id,
                        group_id=s.group_id,
                        split=s.split,
                        schema_family=s.schema_family,
                        kind=s.question.type,
                        teacher_model=f"{args.teacher}#thinking_marginal_k{args.rollouts}",
                        teacher_revision="local",
                        permutation=0,
                        canonical_option_ids=rp.canonical_option_ids,
                        codes_by_option=rp.codes_by_option,
                        logp_vocab=[float(x) for x in agg_lp.tolist()],
                        valid_mass=mean_vm,
                        prompt_tokens=max(len(p) for p in closed_pids),
                    )
                )

        shard_path = out_dir / f"shard_{shard_idx:05d}.parquet"
        write_teacher_shard_atomic(rows_out, shard_path)
        total_written += len(rows_out)
        shard_idx += 1
        print(f"[label_local] wrote {shard_path.name} ({total_written} rows total, low_vm={low_vm_count})", flush=True)

    return {"written_rows": total_written, "shards": shard_idx, "low_vm_count": low_vm_count}


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    from transformers import AutoTokenizer

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = load_dataset_jsonl(Path(args.input_jsonl))
    if args.thinking_only:
        samples = [s for s in samples if (s.metadata or {}).get("teacher_mode") == "thinking_marginal"]
    if args.max_samples > 0:
        samples = samples[: args.max_samples]

    done_ids, start_shard_idx = _load_completed_ids(out_dir)
    pending = [s for s in samples if s.sample_id not in done_ids]
    print(
        f"[label_local] teacher={args.teacher} mode={args.mode} backend={args.backend} "
        f"total={len(samples)} completed={len(done_ids)} pending={len(pending)}"
    )
    if not pending:
        print("[label_local] All samples already labeled; nothing to do.")
        return

    tokenizer = AutoTokenizer.from_pretrained(args.teacher)
    if args.backend == "vllm":
        res = _run_vllm_backend(args, pending, tokenizer, out_dir, start_shard_idx)
    else:
        res = _run_transformers_backend(args, pending, tokenizer, out_dir, start_shard_idx)

    summary = {
        **res,
        "teacher": args.teacher,
        "mode": args.mode,
        "backend": args.backend,
        "rollouts": args.rollouts if args.mode == "thinking_marginal" else 1,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("DONE:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
