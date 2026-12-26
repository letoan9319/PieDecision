"""Standalone portable teacher labeler for Google Colab (G4/A100/L4) / RunPod / local CUDA GPUs.

Supports both Qwen4 (`Qwen/Qwen4-35B-A3B` BF16 / FP8, `qwen4_tiktoken`, `reasoning_effort`,
`trust_remote_code=True`) and Qwen3.8/Qwen3.5 (`enable_thinking`):
1. `--mode fast`: 1-pass no-thinking exact option logprobs (`reasoning_effort="off"` for Qwen4,
   `enable_thinking=False` for Qwen3.x), optional `--permutations 2` to remove position bias.
2. `--mode thinking_marginal`: System-2 -> System-1 Reasoning-Marginal distillation
   (*One Model, Two Speeds*, arXiv Dec 2026) — samples K thinking chains stopping at `</think>`,
   assembles exact token-ID prefixes ending with the model's authoritative closing `</think>`
   separator, scores full-vocab option logprobs, and averages probabilities across chains.
3. `--jobs-json`: loads the vLLM engine ONCE and runs multiple extraction jobs sequentially
   (e.g. dev 1,200 + dev_ext_v13 500 + v1_3 new 2,000 thinking + reused 10,000 fast 2-perm).

Hardware guide:
- Colab G4 (RTX PRO 6000 Blackwell, 96 GB VRAM, ~177 GiB RAM):
  `Qwen/Qwen4-35B-A3B` (BF16, `105.84 GiB` disk: ~66 GiB VRAM + ~41 GiB host-offloaded N-gram)
  with `--backend vllm --dtype bfloat16 --trust-remote-code --max-num-seqs 16`.
- A100 80GB / H100: `Qwen/Qwen3.8-27B` BF16 (`--backend vllm`).
- L4 24GB / RTX 4090: `Qwen/Qwen3.8-27B` (`--backend transformers --load-in-4bit`).

Atomic shard resume: interrupts on Colab timeouts safely resume from the last completed shard.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import time
from collections.abc import Mapping, Set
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


def detect_teacher_family(teacher: str) -> str:
    """Detect prompt/tokenizer convention from HF repo ID or local path."""
    lower = teacher.lower()
    if "qwen4" in lower or "qwen-4" in lower:
        return "qwen4"
    return "qwen3"


def _extract_token_ids(raw_ids: Any) -> list[int]:
    if isinstance(raw_ids, Mapping) and "input_ids" in raw_ids:
        val = raw_ids["input_ids"]
        return [int(x) for x in (val[0] if val and isinstance(val[0], list) else val)]
    if hasattr(raw_ids, "input_ids"):
        val = raw_ids.input_ids
        return [int(x) for x in (val[0] if val and isinstance(val[0], list) else val)]
    return [int(x) for x in raw_ids]


def build_chat_prefix_ids(
    tokenizer: Any,
    user_prompt: str,
    *,
    teacher_family: str,
    enable_thinking: bool,
    reasoning_effort: str = "low",
) -> tuple[list[int], dict[str, Any]]:
    """Render official chat template directly to authoritative token IDs.

    Crucial for Qwen4 (`qwen4_tiktoken`), where re-tokenizing a rendered string with
    `tokenizer.encode(...)` can corrupt protocol control tokens (`<|im_start|>`, `<think>`, etc.).
    """
    messages = [{"role": "user", "content": user_prompt}]
    if teacher_family == "qwen4":
        candidates: list[dict[str, Any]] = (
            [{"reasoning_effort": reasoning_effort}]
            if enable_thinking
            else [{"reasoning_effort": "off"}, {"reasoning_effort": "none"}]
        )
    else:
        candidates = [{"enable_thinking": enable_thinking}, {}]

    last_err: Exception | None = None
    for kw in candidates:
        try:
            rendered_text = str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    **kw,
                )
            )
            if not enable_thinking:
                tail = rendered_text[-64:]
                if "<think>" in tail and "</think>" not in tail:
                    continue
            raw_ids = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                **kw,
            )
            return _extract_token_ids(raw_ids), kw
        except (TypeError, ValueError) as exc:
            last_err = exc
            continue

    raise RuntimeError(
        f"Failed to render chat prefix for teacher_family={teacher_family!r}, "
        f"enable_thinking={enable_thinking} with candidates={candidates}; last_err={last_err}"
    )


def resolve_close_think_token_ids(tokenizer: Any, *, teacher_family: str) -> list[int]:
    """Extract the model's exact closing `</think>` + separator token IDs from its no-think template."""
    close_tok_id = tokenizer.convert_tokens_to_ids("</think>")
    unk_id = getattr(tokenizer, "unk_token_id", None)
    valid_close_id = (
        int(close_tok_id)
        if isinstance(close_tok_id, int) and close_tok_id >= 0 and close_tok_id != unk_id
        else None
    )

    try:
        no_think_ids, _ = build_chat_prefix_ids(
            tokenizer,
            "ping",
            teacher_family=teacher_family,
            enable_thinking=False,
        )
        if valid_close_id is not None and valid_close_id in no_think_ids:
            # Use the last occurrence so we capture the exact post-`</think>` separator tokens
            last_pos = len(no_think_ids) - 1 - no_think_ids[::-1].index(valid_close_id)
            tail = no_think_ids[last_pos:]
            if tail:
                return [int(x) for x in tail]
    except Exception:
        pass

    if valid_close_id is not None:
        nl = [int(x) for x in tokenizer.encode("\n\n", add_special_tokens=False)]
        return [valid_close_id, *nl]
    return [int(x) for x in tokenizer.encode("</think>\n\n", add_special_tokens=False)]


def assemble_stage2_token_ids(
    prefix_ids: list[int],
    thought_token_ids: list[int],
    close_think_ids: list[int],
    *,
    max_model_len: int,
    eos_token_id: int | None = None,
) -> list[int]:
    """Assemble Stage-2 scoring token IDs while guaranteeing `close_think_ids` is never truncated."""
    cleaned = [int(t) for t in thought_token_ids]
    close_head = int(close_think_ids[0]) if close_think_ids else None
    while cleaned and (
        (eos_token_id is not None and cleaned[-1] == eos_token_id)
        or (close_head is not None and cleaned[-1] == close_head)
    ):
        cleaned.pop()

    budget = max(1, int(max_model_len) - 1)
    max_thought = max(0, budget - len(prefix_ids) - len(close_think_ids))
    if len(cleaned) > max_thought:
        cleaned = cleaned[:max_thought]

    assembled = [int(x) for x in prefix_ids] + cleaned + [int(x) for x in close_think_ids]
    if len(assembled) > budget:
        # Extreme edge case: even prefix + close_think exceeds budget; keep close_think intact
        keep_prefix = max(1, budget - len(close_think_ids))
        assembled = [int(x) for x in prefix_ids[:keep_prefix]] + [int(x) for x in close_think_ids]
    return assembled


def build_vllm_engine_kwargs(
    *,
    teacher: str,
    revision: str = "",
    dtype: str = "auto",
    quantization: str = "",
    max_model_len: int = 3072,
    max_num_seqs: int = 16,
    gpu_memory_utilization: float = 0.90,
    kv_cache_dtype: str = "auto",
    trust_remote_code: bool = False,
    supported_params: Set[str] | None = None,
) -> dict[str, Any]:
    """Build vLLM LLM(...) kwargs with Qwen4 BF16/FP8 support and safe EngineArgs filtering."""
    family = detect_teacher_family(teacher)
    effective_trust = bool(trust_remote_code or family == "qwen4")

    raw: dict[str, Any] = {
        "dtype": dtype,
        "trust_remote_code": effective_trust,
        "language_model_only": True,
        "max_model_len": int(max_model_len),
        "max_num_seqs": int(max_num_seqs),
        "gpu_memory_utilization": float(gpu_memory_utilization),
        "enable_prefix_caching": True,
        "logprobs_mode": "raw_logprobs",
        "kv_cache_dtype": kv_cache_dtype,
    }
    if revision.strip():
        raw["revision"] = revision.strip()
    if quantization.strip():
        raw["quantization"] = quantization.strip()

    if supported_params is None:
        from vllm.engine.arg_utils import EngineArgs

        supported_params = set(inspect.signature(EngineArgs.__init__).parameters) | set(
            getattr(EngineArgs, "__dataclass_fields__", {})
        )

    cleaned: dict[str, Any] = {}
    dropped: list[str] = []
    for k, v in raw.items():
        if k in supported_params:
            cleaned[k] = v
        else:
            dropped.append(k)
    if dropped:
        print(f"[label_local] Dropped unsupported vLLM EngineArgs kwargs: {dropped}", flush=True)
    return cleaned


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


def build_teacher_label_row(
    sample: DecisionSample,
    *,
    option_ids: list[str],
    codes_by_option: list[str],
    logp_vocab: np.ndarray | list[float],
    valid_mass: float,
    teacher_run_id: str,
    permutation: int,
    prompt_hash: str,
) -> TeacherLabelRow:
    """Build a schema-verified TeacherLabelRow compatible with `write_teacher_shard_atomic`."""
    lp_list = [float(min(float(x), 0.0)) for x in np.asarray(logp_vocab, dtype=np.float64).tolist()]
    vm_clamped = float(max(0.0, min(float(valid_mass), 1.0)))
    return TeacherLabelRow(
        sample_id=sample.sample_id,
        group_id=sample.group_id,
        split=sample.split,
        schema_id=sample.schema_id,
        kind=sample.question.type,
        option_ids=list(option_ids),
        codes_by_option=list(codes_by_option),
        logp_vocab=lp_list,
        valid_mass=vm_clamped,
        gold_id=sample.gold_id,
        gold_source=sample.gold_source,
        teacher_run_id=teacher_run_id,
        permutation=int(permutation),
        prompt_hash=prompt_hash,
    )


def compute_job_config_hash(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Portable Qwen4 BF16 / Qwen3.8 teacher labeler (fast 1-pass or System-2 thinking marginals)"
    )
    p.add_argument("--teacher", default="Qwen/Qwen3.8-27B", help="HF model ID or local path")
    p.add_argument("--revision", default="", help="Optional pinned HF commit SHA (e.g. Qwen4 BF16 SHA)")
    p.add_argument("--input-jsonl", default="", help="Dataset JSONL (e.g. v1_3/train_base_v13_new.jsonl)")
    p.add_argument("--output-dir", default="", help="Output dir for atomic shard_XXXXX.parquet files")
    p.add_argument(
        "--jobs-json",
        default="",
        help="Optional JSON list of batch extraction jobs to execute in ONE vLLM lifecycle",
    )
    p.add_argument("--mode", choices=["fast", "thinking_marginal"], default="thinking_marginal")
    p.add_argument("--backend", choices=["vllm", "transformers"], default="vllm")
    p.add_argument("--dtype", choices=["auto", "bfloat16", "float16"], default="auto")
    p.add_argument("--kv-cache-dtype", default="auto", help="vLLM kv_cache_dtype (auto, fp8, nvfp4)")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--trust-remote-code", action="store_true", help="Required for Qwen4 (auto-enabled for Qwen4 IDs)")
    p.add_argument("--load-in-4bit", action="store_true", help="4-bit NF4 load (transformers backend, fits 24GB GPU)")
    p.add_argument("--quantization", default="", help="Optional vLLM quantization (e.g. fp8, awq, bitsandbytes)")
    p.add_argument("--reasoning-effort", default="low", help="Qwen4 reasoning_effort in thinking_marginal mode (low/high/xhigh)")
    p.add_argument("--rollouts", type=int, default=4, help="System-2 thinking rollouts per sample")
    p.add_argument("--think-temperature", type=float, default=0.6)
    p.add_argument("--think-top-p", type=float, default=0.95)
    p.add_argument("--max-thinking-tokens", type=int, default=384)
    p.add_argument("--permutations", type=int, default=1, help="Option permutations per sample (fast mode)")
    p.add_argument("--max-model-len", type=int, default=3072)
    p.add_argument("--max-num-seqs", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--shard-size", type=int, default=100)
    p.add_argument("--max-samples", type=int, default=0, help="Limit samples for smoke test (0=all)")
    p.add_argument("--thinking-only", action="store_true", help="Only label rows with metadata.teacher_mode=='thinking_marginal'")
    p.add_argument("--exclude-thinking", action="store_true", help="Exclude rows with metadata.teacher_mode=='thinking_marginal'")
    p.add_argument("--base-only", action="store_true", help="Exclude coupled b2_pair rows")
    p.add_argument("--seed", type=int, default=17)
    return p.parse_args()


def _load_completed_ids(out_dir: Path, *, expected_perms: int = 1) -> tuple[set[str], int]:
    perms_seen: dict[str, set[int]] = {}
    shards = sorted(out_dir.glob("shard_*.parquet"))
    for pq_path in shards:
        for row in read_teacher_shard(pq_path):
            perms_seen.setdefault(row.sample_id, set()).add(int(row.permutation))
    done = {sid for sid, pset in perms_seen.items() if len(pset) >= expected_perms}
    next_idx = len(shards)
    return done, next_idx


def _ensure_closed_think(prefix_with_think: str, generated_thought: str) -> str:
    txt = generated_thought
    if "</think>" in txt:
        txt = txt.split("</think>", 1)[0]
    return prefix_with_think + txt.rstrip() + "\n</think>\n"


def _filter_samples(
    samples: list[DecisionSample],
    *,
    base_only: bool = False,
    thinking_only: bool = False,
    exclude_thinking: bool = False,
    max_samples: int = 0,
) -> list[DecisionSample]:
    out = list(samples)
    if base_only:
        out = [s for s in out if "b2_pair" not in (s.metadata or {})]
    if thinking_only:
        out = [s for s in out if (s.metadata or {}).get("teacher_mode") == "thinking_marginal"]
    if exclude_thinking:
        out = [s for s in out if (s.metadata or {}).get("teacher_mode") != "thinking_marginal"]
    if max_samples > 0:
        out = out[:max_samples]
    return out


def _build_code_token_map(tokenizer: Any) -> dict[str, int]:
    code_map: dict[str, int] = {}
    for code in DEFAULT_CODES:
        ids = list(tokenizer.encode(code, add_special_tokens=False))
        if len(ids) != 1:
            raise RuntimeError(f"Option code {code!r} tokenized to {len(ids)} tokens: {ids}")
        code_map[code] = int(ids[0])
    if len(set(code_map.values())) != len(code_map):
        raise RuntimeError(f"Duplicate token IDs in option code map: {code_map}")
    return code_map


def _init_vllm_engine(args: argparse.Namespace) -> Any:
    from vllm import LLM

    family = detect_teacher_family(args.teacher)
    effective_dtype = args.dtype
    if effective_dtype == "auto" and "fp8" not in args.teacher.lower():
        effective_dtype = "bfloat16"

    vllm_kwargs = build_vllm_engine_kwargs(
        teacher=args.teacher,
        revision=args.revision,
        dtype=effective_dtype,
        quantization=args.quantization,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        kv_cache_dtype=args.kv_cache_dtype,
        trust_remote_code=args.trust_remote_code or (family == "qwen4"),
    )
    print(f"[label_local] Initializing vLLM LLM(model={args.teacher!r}, kwargs={vllm_kwargs})", flush=True)
    try:
        return LLM(model=args.teacher, **vllm_kwargs)
    except TypeError as exc:
        if "language_model_only" in vllm_kwargs and "language_model_only" in str(exc):
            fallback = dict(vllm_kwargs)
            fallback.pop("language_model_only", None)
            fallback.setdefault("limit_mm_per_prompt", {"image": 0, "video": 0})
            print("[label_local] Retrying vLLM without language_model_only (using limit_mm_per_prompt=0)", flush=True)
            return LLM(model=args.teacher, **fallback)
        raise


def _run_vllm_job_on_engine(
    llm: Any,
    *,
    teacher: str,
    revision: str,
    teacher_family: str,
    tokenizer: Any,
    code_map: dict[str, int],
    close_think_ids: list[int],
    samples: list[DecisionSample],
    out_dir: Path,
    start_shard_idx: int,
    mode: str,
    permutations: int,
    rollouts: int,
    reasoning_effort: str,
    think_temperature: float,
    think_top_p: float,
    max_thinking_tokens: int,
    max_model_len: int,
    shard_size: int,
    seed: int,
) -> dict[str, Any]:
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    encode_fn = lambda txt: list(tokenizer.encode(txt, add_special_tokens=False))  # noqa: E731
    shard_idx = start_shard_idx
    total_written = 0
    low_vm_count = 0
    vm_all: list[float] = []
    rev_tag = revision.strip() or "local"
    effort_tag = f"_{reasoning_effort}" if (teacher_family == "qwen4" and mode == "thinking_marginal") else ""
    teacher_run_id = (
        f"{teacher}@{rev_tag}#fast_p{permutations}"
        if mode == "fast"
        else f"{teacher}@{rev_tag}#thinking_k{rollouts}{effort_tag}"
    )
    config_hash = compute_job_config_hash(
        {
            "teacher": teacher,
            "revision": rev_tag,
            "mode": mode,
            "permutations": permutations if mode == "fast" else 1,
            "rollouts": rollouts if mode == "thinking_marginal" else 1,
            "reasoning_effort": reasoning_effort if mode == "thinking_marginal" else "off",
            "max_model_len": max_model_len,
            "seed": seed,
        }
    )

    for sh_start in range(0, len(samples), shard_size):
        chunk = samples[sh_start : sh_start + shard_size]
        rows_out: list[TeacherLabelRow] = []

        if mode == "fast":
            prompts_tok: list[Any] = []
            params_list: list[Any] = []
            meta_items: list[tuple[DecisionSample, int, Any, list[int]]] = []
            for s in chunk:
                for perm in range(permutations):
                    rp = render_prompt(s.state, s.question, permutation=perm, seed=seed, sample_id=s.sample_id)
                    if teacher_family == "qwen4":
                        pids, _ = build_chat_prefix_ids(
                            tokenizer,
                            rp.user_prompt,
                            teacher_family=teacher_family,
                            enable_thinking=False,
                        )
                        tids = [code_map[c] for c in rp.codes_by_option]
                    else:
                        pids, _ = build_chat_prefix_ids(
                            tokenizer,
                            rp.user_prompt,
                            teacher_family=teacher_family,
                            enable_thinking=False,
                        )
                        tids = [code_map[c] for c in rp.codes_by_option]
                        if not pids:
                            v = verify_option_code_tokens(rp.user_prompt, rp.codes_by_option, encode_fn)
                            pids, tids = v.prefix_ids, v.token_ids_by_option
                    if len(pids) >= max_model_len:
                        pids = pids[: max_model_len - 1]
                    prompts_tok.append(TokensPrompt(prompt_token_ids=pids))
                    params_list.append(SamplingParams(max_tokens=1, temperature=0.0, logprob_token_ids=tids))
                    meta_items.append((s, perm, rp, tids))

            outputs = llm.generate(prompts_tok, sampling_params=params_list, use_tqdm=True)
            for (s, perm, rp, tids), out in zip(meta_items, outputs, strict=True):
                step0 = out.outputs[0].logprobs[0]
                raw_map = {int(tid): float(obj.logprob) for tid, obj in step0.items()}
                lp = depermute_logprobs(raw_map, tids)
                vm = valid_mass_from_logp(lp)
                vm_all.append(vm)
                if vm < 0.80:
                    low_vm_count += 1
                rows_out.append(
                    build_teacher_label_row(
                        s,
                        option_ids=rp.canonical_option_ids,
                        codes_by_option=rp.codes_by_option,
                        logp_vocab=lp,
                        valid_mass=vm,
                        teacher_run_id=teacher_run_id,
                        permutation=perm,
                        prompt_hash=rp.prompt_hash,
                    )
                )
        else:
            # System-2 Thinking Marginals: Stage 1 sample K thinking chains -> Stage 2 exact option logprobs
            rp_list = [
                render_prompt(s.state, s.question, permutation=0, seed=seed, sample_id=s.sample_id)
                for s in chunk
            ]
            think_prefix_ids_list: list[list[int]] = []
            think_prompts: list[Any] = []
            for rp in rp_list:
                pids, _ = build_chat_prefix_ids(
                    tokenizer,
                    rp.user_prompt,
                    teacher_family=teacher_family,
                    enable_thinking=True,
                    reasoning_effort=reasoning_effort,
                )
                think_prefix_ids_list.append(pids)
                think_prompts.append(TokensPrompt(prompt_token_ids=pids))

            stop_tok_ids = [close_think_ids[0]] if close_think_ids else None
            think_params = SamplingParams(
                n=int(rollouts),
                temperature=float(think_temperature),
                top_p=float(think_top_p),
                max_tokens=int(max_thinking_tokens),
                stop=["</think>"],
                stop_token_ids=stop_tok_ids,
            )
            think_outs = llm.generate(think_prompts, sampling_params=think_params, use_tqdm=True)

            score_prompts: list[Any] = []
            score_params: list[Any] = []
            score_map: list[tuple[int, list[int]]] = []
            eos_id = getattr(tokenizer, "eos_token_id", None)
            for idx_s, (rp, pref_ids, t_out) in enumerate(
                zip(rp_list, think_prefix_ids_list, think_outs, strict=True)
            ):
                tids = [code_map[c] for c in rp.codes_by_option]
                for cand in t_out.outputs:
                    stage2_ids = assemble_stage2_token_ids(
                        prefix_ids=pref_ids,
                        thought_token_ids=list(cand.token_ids),
                        close_think_ids=close_think_ids,
                        max_model_len=max_model_len,
                        eos_token_id=eos_id,
                    )
                    score_prompts.append(TokensPrompt(prompt_token_ids=stage2_ids))
                    score_params.append(SamplingParams(max_tokens=1, temperature=0.0, logprob_token_ids=tids))
                    score_map.append((idx_s, tids))

            score_outs = llm.generate(score_prompts, sampling_params=score_params, use_tqdm=True)
            rollouts_by_sample: list[list[np.ndarray]] = [[] for _ in chunk]
            for (idx_s, tids), s_out in zip(score_map, score_outs, strict=True):
                step0 = s_out.outputs[0].logprobs[0]
                raw_map = {int(tid): float(obj.logprob) for tid, obj in step0.items()}
                rollouts_by_sample[idx_s].append(depermute_logprobs(raw_map, tids))

            for idx_s, (s, rp) in enumerate(zip(chunk, rp_list, strict=True)):
                agg_lp, mean_vm = aggregate_thinking_rollout_logprobs(rollouts_by_sample[idx_s])
                vm_all.append(mean_vm)
                if mean_vm < 0.80:
                    low_vm_count += 1
                rows_out.append(
                    build_teacher_label_row(
                        s,
                        option_ids=rp.canonical_option_ids,
                        codes_by_option=rp.codes_by_option,
                        logp_vocab=agg_lp,
                        valid_mass=mean_vm,
                        teacher_run_id=teacher_run_id,
                        permutation=0,
                        prompt_hash=rp.prompt_hash,
                    )
                )

        shard_path = out_dir / f"shard_{shard_idx:05d}.parquet"
        write_teacher_shard_atomic(
            rows_out,
            shard_path,
            config_hash=config_hash,
            metadata={"teacher_run_id": teacher_run_id, "mode": mode},
        )
        total_written += len(rows_out)
        shard_idx += 1
        sh_vm = float(np.mean([r.valid_mass for r in rows_out])) if rows_out else 0.0
        sh_min_vm = float(np.min([r.valid_mass for r in rows_out])) if rows_out else 0.0
        print(
            f"[label_local] wrote {shard_path.name} ({total_written} rows, "
            f"shard_mean_vm={sh_vm:.4f}, shard_min_vm={sh_min_vm:.4f}, low_vm={low_vm_count})",
            flush=True,
        )

    return {
        "written_rows": total_written,
        "shards": shard_idx,
        "low_vm_count": low_vm_count,
        "mean_valid_mass": float(np.mean(vm_all)) if vm_all else 0.0,
        "min_valid_mass": float(np.min(vm_all)) if vm_all else 0.0,
    }


def _run_transformers_backend(
    args: argparse.Namespace,
    samples: list[DecisionSample],
    tokenizer: Any,
    out_dir: Path,
    start_shard_idx: int,
    *,
    teacher_family: str,
    close_think_ids: list[int],
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM

    load_kwargs: dict[str, Any] = {
        "device_map": "auto",
        "trust_remote_code": bool(args.trust_remote_code or teacher_family == "qwen4"),
    }
    if args.revision.strip():
        load_kwargs["revision"] = args.revision.strip()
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

        if teacher_family == "qwen3":
            model = Qwen3_5ForCausalLM.from_pretrained(args.teacher, use_kernels=False, **load_kwargs)
        else:
            model = AutoModelForCausalLM.from_pretrained(args.teacher, **load_kwargs)
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(args.teacher, **load_kwargs)
    model.eval()
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_id = int(tokenizer.pad_token_id)

    code_map = _build_code_token_map(tokenizer)
    device = next(model.parameters()).device
    rev_tag = args.revision.strip() or "local"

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
    vm_all: list[float] = []
    teacher_run_id = (
        f"{args.teacher}@{rev_tag}#fast_p{args.permutations}"
        if args.mode == "fast"
        else f"{args.teacher}@{rev_tag}#thinking_k{args.rollouts}"
    )
    config_hash = compute_job_config_hash(
        {
            "teacher": args.teacher,
            "revision": rev_tag,
            "mode": args.mode,
            "backend": "transformers",
            "load_in_4bit": bool(args.load_in_4bit),
            "permutations": args.permutations if args.mode == "fast" else 1,
            "rollouts": args.rollouts if args.mode == "thinking_marginal" else 1,
            "seed": args.seed,
        }
    )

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
                    pids, _ = build_chat_prefix_ids(
                        tokenizer,
                        rp.user_prompt,
                        teacher_family=teacher_family,
                        enable_thinking=False,
                    )
                    tids = [code_map[c] for c in rp.codes_by_option]
                    pids_list.append(pids[: args.max_model_len - 1])
                    tids_list.append(tids)
                    meta_items.append((s, perm, rp))
            lps = _score_logprobs_batch(pids_list, tids_list)
            for (s, perm, rp), lp in zip(meta_items, lps, strict=True):
                vm = valid_mass_from_logp(lp)
                vm_all.append(vm)
                if vm < 0.80:
                    low_vm_count += 1
                rows_out.append(
                    build_teacher_label_row(
                        s,
                        option_ids=rp.canonical_option_ids,
                        codes_by_option=rp.codes_by_option,
                        logp_vocab=lp,
                        valid_mass=vm,
                        teacher_run_id=teacher_run_id,
                        permutation=perm,
                        prompt_hash=rp.prompt_hash,
                    )
                )
        else:
            eos_list = [tokenizer.eos_token_id] + ([close_think_ids[0]] if close_think_ids else [])
            for s in chunk:
                rp = render_prompt(s.state, s.question, permutation=0, seed=args.seed, sample_id=s.sample_id)
                pref_ids, _ = build_chat_prefix_ids(
                    tokenizer,
                    rp.user_prompt,
                    teacher_family=teacher_family,
                    enable_thinking=True,
                    reasoning_effort=args.reasoning_effort,
                )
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
                closed_pids = [
                    assemble_stage2_token_ids(
                        prefix_ids=pref_ids,
                        thought_token_ids=row_g[len(pref_ids) :].tolist(),
                        close_think_ids=close_think_ids,
                        max_model_len=args.max_model_len,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                    for row_g in gen
                ]
                roll_lps = _score_logprobs_batch(closed_pids, [tids] * len(closed_pids))
                agg_lp, mean_vm = aggregate_thinking_rollout_logprobs(roll_lps)
                vm_all.append(mean_vm)
                if mean_vm < 0.80:
                    low_vm_count += 1
                rows_out.append(
                    build_teacher_label_row(
                        s,
                        option_ids=rp.canonical_option_ids,
                        codes_by_option=rp.codes_by_option,
                        logp_vocab=agg_lp,
                        valid_mass=mean_vm,
                        teacher_run_id=teacher_run_id,
                        permutation=0,
                        prompt_hash=rp.prompt_hash,
                    )
                )

        shard_path = out_dir / f"shard_{shard_idx:05d}.parquet"
        write_teacher_shard_atomic(
            rows_out,
            shard_path,
            config_hash=config_hash,
            metadata={"teacher_run_id": teacher_run_id, "mode": args.mode},
        )
        total_written += len(rows_out)
        shard_idx += 1
        print(f"[label_local] wrote {shard_path.name} ({total_written} rows total, low_vm={low_vm_count})", flush=True)

    return {
        "written_rows": total_written,
        "shards": shard_idx,
        "low_vm_count": low_vm_count,
        "mean_valid_mass": float(np.mean(vm_all)) if vm_all else 0.0,
        "min_valid_mass": float(np.min(vm_all)) if vm_all else 0.0,
    }


def _resolve_job_list(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.jobs_json:
        raw = json.loads(Path(args.jobs_json).read_text(encoding="utf-8"))
        if not isinstance(raw, list) or not raw:
            raise ValueError("--jobs-json must contain a non-empty JSON list of job specs")
        return [dict(item) for item in raw]
    if not args.input_jsonl or not args.output_dir:
        raise ValueError("Provide either --jobs-json OR both --input-jsonl and --output-dir")
    return [
        {
            "name": Path(args.output_dir).name,
            "input_jsonl": args.input_jsonl,
            "output_dir": args.output_dir,
            "mode": args.mode,
            "permutations": args.permutations,
            "rollouts": args.rollouts,
            "reasoning_effort": args.reasoning_effort,
            "think_temperature": args.think_temperature,
            "think_top_p": args.think_top_p,
            "max_thinking_tokens": args.max_thinking_tokens,
            "shard_size": args.shard_size,
            "max_samples": args.max_samples,
            "thinking_only": args.thinking_only,
            "exclude_thinking": args.exclude_thinking,
            "base_only": args.base_only,
            "seed": args.seed,
        }
    ]


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    from transformers import AutoTokenizer

    teacher_family = detect_teacher_family(args.teacher)
    trust_rc = bool(args.trust_remote_code or teacher_family == "qwen4")
    jobs = _resolve_job_list(args)

    # Pre-check pending work before loading a large 105 GB model!
    prepared_jobs: list[tuple[dict[str, Any], list[DecisionSample], int]] = []
    for job in jobs:
        out_dir = Path(job["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        mode = str(job.get("mode", args.mode))
        perms = int(job.get("permutations", args.permutations)) if mode == "fast" else 1
        samples = _filter_samples(
            load_dataset_jsonl(Path(job["input_jsonl"])),
            base_only=bool(job.get("base_only", False)),
            thinking_only=bool(job.get("thinking_only", False)),
            exclude_thinking=bool(job.get("exclude_thinking", False)),
            max_samples=int(job.get("max_samples", 0)),
        )
        done_ids, start_shard_idx = _load_completed_ids(out_dir, expected_perms=perms)
        pending = [s for s in samples if s.sample_id not in done_ids]
        print(
            f"[label_local] job={job.get('name', out_dir.name)} mode={mode} perms={perms} "
            f"total={len(samples)} completed={len(done_ids)} pending={len(pending)}",
            flush=True,
        )
        if pending:
            prepared_jobs.append((job, pending, start_shard_idx))

    if not prepared_jobs:
        print("[label_local] All jobs already complete; skipping model load.")
        return

    tok_kwargs: dict[str, Any] = {"trust_remote_code": trust_rc}
    if args.revision.strip():
        tok_kwargs["revision"] = args.revision.strip()
    tokenizer = AutoTokenizer.from_pretrained(args.teacher, **tok_kwargs)
    code_map = _build_code_token_map(tokenizer)
    close_think_ids = resolve_close_think_token_ids(tokenizer, teacher_family=teacher_family)
    print(
        f"[label_local] teacher_family={teacher_family} trust_remote_code={trust_rc} "
        f"close_think_ids={close_think_ids}",
        flush=True,
    )

    all_summaries: list[dict[str, Any]] = []
    if args.backend == "vllm":
        llm = _init_vllm_engine(args)
        for job, pending, start_shard_idx in prepared_jobs:
            t_job = time.perf_counter()
            out_dir = Path(job["output_dir"])
            mode = str(job.get("mode", args.mode))
            res = _run_vllm_job_on_engine(
                llm,
                teacher=args.teacher,
                revision=args.revision,
                teacher_family=teacher_family,
                tokenizer=tokenizer,
                code_map=code_map,
                close_think_ids=close_think_ids,
                samples=pending,
                out_dir=out_dir,
                start_shard_idx=start_shard_idx,
                mode=mode,
                permutations=int(job.get("permutations", args.permutations)),
                rollouts=int(job.get("rollouts", args.rollouts)),
                reasoning_effort=str(job.get("reasoning_effort", args.reasoning_effort)),
                think_temperature=float(job.get("think_temperature", args.think_temperature)),
                think_top_p=float(job.get("think_top_p", args.think_top_p)),
                max_thinking_tokens=int(job.get("max_thinking_tokens", args.max_thinking_tokens)),
                max_model_len=int(args.max_model_len),
                shard_size=int(job.get("shard_size", args.shard_size)),
                seed=int(job.get("seed", args.seed)),
            )
            summary = {
                **res,
                "job_name": job.get("name", out_dir.name),
                "teacher": args.teacher,
                "revision": args.revision or "default",
                "dtype": args.dtype,
                "mode": mode,
                "backend": "vllm",
                "permutations": int(job.get("permutations", args.permutations)) if mode == "fast" else 1,
                "rollouts": int(job.get("rollouts", args.rollouts)) if mode == "thinking_marginal" else 1,
                "reasoning_effort": str(job.get("reasoning_effort", args.reasoning_effort)) if mode == "thinking_marginal" else "off",
                "elapsed_seconds": round(time.perf_counter() - t_job, 1),
            }
            (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            all_summaries.append(summary)
            print("JOB DONE:", json.dumps(summary, indent=2), flush=True)
    else:
        if len(prepared_jobs) > 1:
            raise ValueError("--jobs-json multi-job mode currently requires --backend vllm")
        job, pending, start_shard_idx = prepared_jobs[0]
        out_dir = Path(job["output_dir"])
        res = _run_transformers_backend(
            args,
            pending,
            tokenizer,
            out_dir,
            start_shard_idx,
            teacher_family=teacher_family,
            close_think_ids=close_think_ids,
        )
        summary = {
            **res,
            "teacher": args.teacher,
            "revision": args.revision or "default",
            "mode": args.mode,
            "backend": "transformers",
            "rollouts": args.rollouts if args.mode == "thinking_marginal" else 1,
            "elapsed_seconds": round(time.perf_counter() - t0, 1),
        }
        (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        all_summaries.append(summary)
        print("DONE:", json.dumps(summary, indent=2), flush=True)

    print(
        f"[label_local] ALL COMPLETE in {round(time.perf_counter() - t0, 1)}s "
        f"({len(all_summaries)} job(s))",
        flush=True,
    )


if __name__ == "__main__":
    main()
