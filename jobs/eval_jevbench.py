"""Modal NVIDIA L4 JevBench evaluation job (jevbench-240 + jevbench-mini via vLLM prefix caching)."""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path
from typing import Any

import modal
import numpy as np

from jobs.common import (
    MODEL_CACHE_DIR,
    MODEL_CACHE_VOL,
    RUNS_DIR,
    RUNS_VOL,
    compute_cost_summary,
    init_vllm_llm,
    jevbench_vllm_image,
    load_configs_in_container,
    model_snapshot_dir,
    optional_hf_secrets,
    peak_host_rss_mb,
    render_chat_prefix_no_thinking,
    shutdown_vllm_llm,
)

app = modal.App("piedecision-jevbench")


def _extract_vllm_logprobs_chunk(
    llm: Any,
    prefix_ids_list: list[list[int]],
    token_ids_by_option_list: list[list[int]],
) -> list[tuple[np.ndarray, float]]:
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    from piedecision.scoring import depermute_logprobs, valid_mass_from_logp

    prompts = [TokensPrompt(prompt_token_ids=pids) for pids in prefix_ids_list]
    params_list = [
        SamplingParams(
            max_tokens=1,
            temperature=0.0,
            logprob_token_ids=list(tids),
        )
        for tids in token_ids_by_option_list
    ]
    outputs = llm.generate(prompts, sampling_params=params_list, use_tqdm=False)
    results: list[tuple[np.ndarray, float]] = []
    for out, tids in zip(outputs, token_ids_by_option_list, strict=True):
        step0 = out.outputs[0].logprobs[0]
        raw_map = {int(tok_id): float(lp_obj.logprob) for tok_id, lp_obj in step0.items()}
        canonical_lp = depermute_logprobs(raw_map, tids)
        vm = valid_mass_from_logp(canonical_lp)
        results.append((canonical_lp, vm))
    return results


@app.function(
    image=jevbench_vllm_image(),
    gpu="L4",
    cpu=4.0,
    memory=32768,
    min_containers=0,
    max_containers=1,
    startup_timeout=900,
    timeout=3600,
    secrets=optional_hf_secrets(),
    volumes={
        MODEL_CACHE_DIR: MODEL_CACHE_VOL.read_only(),
        RUNS_DIR: RUNS_VOL,
    },
)
def run_jevbench_on_l4(
    *,
    model_key: str,
    merged_model_relpath: str,
    tag: str,
    temperature_cal: float = 1.0,
    temperature_by_type_json: str = "",
    suite: str = "jevbench-240",
    max_num_seqs: int = 16,
    chunk_size: int = 256,
) -> dict[str, Any]:
    """Score all unique JevBench prompts on Modal L4 with vLLM and evaluate mini + 240 suites."""
    import jevbench as jb
    import torch
    from transformers import AutoTokenizer

    from piedecision.jevbench_eval import (
        EXTENDED_CODES,
        collect_unique_jevbench_prompts,
        make_cached_jevbench_callable,
    )
    from piedecision.prompts import verify_option_code_tokens
    from piedecision.serve import ScoringResult

    t_start = time.perf_counter()
    MODEL_CACHE_VOL.reload()
    RUNS_VOL.reload()

    models_cfg, exp_cfg = load_configs_in_container()
    spec = models_cfg["models"][model_key]
    snapshot_path = (
        Path(MODEL_CACHE_DIR) / merged_model_relpath
        if merged_model_relpath
        else model_snapshot_dir(model_key, spec["revision"])
    )
    if not snapshot_path.is_dir():
        raise FileNotFoundError(f"Model directory missing at {snapshot_path}")

    print(
        f"[jevbench-l4] tag={tag} model={snapshot_path} T_cal={temperature_cal} "
        f"T_by_type={temperature_by_type_json or None} suite={suite}",
        flush=True,
    )

    # Step 1: Collect unique prompts grouped by state prefix for maximal prefix caching
    t_col0 = time.perf_counter()
    unique_prompts = collect_unique_jevbench_prompts(suite)
    t_col = time.perf_counter() - t_col0
    print(f"[jevbench-l4] collected {len(unique_prompts)} unique prompts for {suite} in {t_col:.1f}s", flush=True)

    # Step 2: Tokenize with verified newline boundary fast path
    t_tok0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        str(snapshot_path),
        trust_remote_code=bool(spec.get("trust_remote_code", False)),
    )
    max_prompt_tokens = int(exp_cfg["prompt_contract"]["max_prompt_tokens"])

    def encode_fn(txt: str) -> list[int]:
        return list(tokenizer.encode(txt, add_special_tokens=False))

    code_map = {c: encode_fn(c)[0] for c in EXTENDED_CODES}
    first_prefix, used_thinking_kwargs = render_chat_prefix_no_thinking(
        tokenizer, unique_prompts[0].user_prompt, spec
    )
    fast_newline_verified = False
    if first_prefix.endswith("\n"):
        v0 = verify_option_code_tokens(
            prefix_text=first_prefix,
            codes_by_option=unique_prompts[0].codes_by_option,
            encode_fn=encode_fn,
            max_prompt_tokens=max_prompt_tokens,
        )
        fast_newline_verified = all(
            v0.code_to_token_id[c] == code_map[c] for c in unique_prompts[0].codes_by_option
        )
    print(
        f"[jevbench-l4] thinking_kwargs={used_thinking_kwargs} "
        f"fast_newline_verified={fast_newline_verified}",
        flush=True,
    )

    prefix_ids_list: list[list[int]] = []
    tids_list: list[list[int]] = []
    max_tok_seen = 0
    for up in unique_prompts:
        prefix_text = str(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": up.user_prompt}],
                tokenize=False,
                add_generation_prompt=True,
                **used_thinking_kwargs,
            )
        )
        if fast_newline_verified and prefix_text.endswith("\n"):
            pids = encode_fn(prefix_text)
            if len(pids) > max_prompt_tokens:
                raise RuntimeError(
                    f"Prompt {up.prompt_hash} length {len(pids)} exceeds max_prompt_tokens={max_prompt_tokens}"
                )
            tids = [code_map[c] for c in up.codes_by_option]
        else:
            v = verify_option_code_tokens(
                prefix_text=prefix_text,
                codes_by_option=up.codes_by_option,
                encode_fn=encode_fn,
                max_prompt_tokens=max_prompt_tokens,
            )
            pids = v.prefix_ids
            tids = v.token_ids_by_option
        max_tok_seen = max(max_tok_seen, len(pids))
        prefix_ids_list.append(pids)
        tids_list.append(tids)

    t_tok = time.perf_counter() - t_tok0
    print(
        f"[jevbench-l4] tokenized {len(prefix_ids_list)} prompts in {t_tok:.1f}s "
        f"(max_prompt_tokens={max_tok_seen})",
        flush=True,
    )

    # Step 3: Load merged/base model in vLLM on L4
    vllm_kwargs = dict(spec.get("vllm_args", {}))
    vllm_kwargs.setdefault("trust_remote_code", bool(spec.get("trust_remote_code", False)))
    vllm_kwargs["max_num_seqs"] = int(max_num_seqs)
    vllm_kwargs["enable_prefix_caching"] = True
    cfg_file = snapshot_path / "config.json"
    if cfg_file.is_file():
        saved_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        if saved_cfg.get("model_type") == "qwen3_5_text":
            vllm_kwargs.pop("language_model_only", None)

    t_load0 = time.perf_counter()
    llm = init_vllm_llm(snapshot_path, vllm_kwargs)
    load_s = time.perf_counter() - t_load0
    print(f"[jevbench-l4] vLLM loaded in {load_s:.1f}s on {torch.cuda.get_device_name(0)}", flush=True)

    # Step 4: Score all unique prompts in state-grouped chunks
    t_inf0 = time.perf_counter()
    score_lookup: dict[str, ScoringResult] = {}
    valid_masses: list[float] = []
    try:
        total = len(unique_prompts)
        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            chunk_res = _extract_vllm_logprobs_chunk(
                llm,
                prefix_ids_list[start:end],
                tids_list[start:end],
            )
            for up, (lp, vm) in zip(unique_prompts[start:end], chunk_res, strict=True):
                score_lookup[up.prompt_hash] = ScoringResult(logp_vocab=lp, valid_mass=vm)
                valid_masses.append(vm)
            if end == total or ((start // chunk_size) + 1) % 8 == 0:
                elapsed = time.perf_counter() - t_inf0
                rate = end / max(elapsed, 1e-6)
                eta = (total - end) / max(rate, 1e-6)
                print(
                    f"[jevbench-l4] scored {end}/{total} ({100.0 * end / total:.1f}%) "
                    f"rate={rate:.1f} prompts/s eta={eta:.0f}s",
                    flush=True,
                )
    finally:
        shutdown_vllm_llm(llm)
    t_inf = time.perf_counter() - t_inf0

    # Step 5: Persist raw prompt scores (enables offline Cascade & T=1 vs T_cal ablations at $0 GPU)
    out_dir = Path(RUNS_DIR) / "jevbench" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    scores_path = out_dir / "prompt_scores.jsonl.gz"
    with gzip.open(scores_path, "wt", encoding="utf-8") as fh:
        for up in unique_prompts:
            sr = score_lookup[up.prompt_hash]
            fh.write(
                json.dumps(
                    {
                        "prompt_hash": up.prompt_hash,
                        "state_hash": up.state_hash,
                        "question_type": up.question_type,
                        "canonical_option_ids": list(up.canonical_option_ids),
                        "logp_vocab": [round(float(x), 6) for x in sr.logp_vocab.tolist()],
                        "valid_mass": round(float(sr.valid_mass), 6),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    # Commit raw GPU scores immediately before CPU report scoring for crash resilience
    RUNS_VOL.commit()

    # Step 6: Run official JevBench scoring for both jevbench-mini and (if requested) jevbench-240
    suites_to_score = ["jevbench-mini", "jevbench-240"] if suite == "jevbench-240" else [suite]
    suite_summaries: dict[str, Any] = {}
    t_by_type = json.loads(temperature_by_type_json) if temperature_by_type_json else None
    cached_fn = make_cached_jevbench_callable(
        score_lookup,
        temperature_cal=temperature_cal,
        temperature_by_type=t_by_type,
    )
    for s_name in suites_to_score:
        t_ev0 = time.perf_counter()
        model_handle = jb.from_callable(cached_fn, name=f"piedecision-{tag}")
        report = jb.evaluate(model_handle, suite=s_name, cache=False, bootstrap=1000, progress=False)
        rep_path = out_dir / f"{s_name}.json.gz"
        report.save(rep_path)
        suite_summaries[s_name] = {
            "overall": report.overall,
            "dimensions": dict(report.dimensions),
            "ci_overall": report.scores.get("ci", {}).get("overall"),
            "eval_seconds": round(time.perf_counter() - t_ev0, 1),
        }
        print(
            f"[jevbench-l4] {tag} {s_name}: overall={report.overall:.4f} dims={report.dimensions}",
            flush=True,
        )

    billable_s = time.perf_counter() - t_start
    vm_arr = np.asarray(valid_masses, dtype=np.float64)
    summary = {
        "tag": tag,
        "model_key": model_key,
        "merged_model_relpath": merged_model_relpath or None,
        "temperature_cal": temperature_cal,
        "temperature_by_type": t_by_type,
        "suite_collected": suite,
        "unique_prompts": len(unique_prompts),
        "max_prompt_tokens": max_tok_seen,
        "gpu_actual": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "cuda_version": torch.version.cuda,
        "peak_host_rss_mb": peak_host_rss_mb(),
        "valid_mass_stats": {
            "mean": round(float(np.mean(vm_arr)), 5),
            "p05": round(float(np.percentile(vm_arr, 5)), 5),
            "min": round(float(np.min(vm_arr)), 5),
            "below_0_80": int(np.sum(vm_arr < 0.80)),
        },
        "timings_seconds": {
            "collect": round(t_col, 1),
            "tokenize": round(t_tok, 1),
            "vllm_load": round(load_s, 1),
            "vllm_score": round(t_inf, 1),
            "prompts_per_sec": round(len(unique_prompts) / max(t_inf, 1e-6), 2),
            "total": round(billable_s, 1),
        },
        "suites": suite_summaries,
        "cost": compute_cost_summary(
            gpu="L4",
            cpu=4.0,
            memory_mib=32768,
            billable_seconds=billable_s,
            unique_accepted_decisions=len(unique_prompts),
        ),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    RUNS_VOL.commit()
    return summary


@app.local_entrypoint()
def main(
    model_key: str = "qwen35_0_8b",
    merged_model_relpath: str = "merged/tiny_0_8b_v1_1",
    tag: str = "tiny_0_8b_v1_1",
    temperature_cal: float = 0.8003,
    temperature_by_type_json: str = "",
    suite: str = "jevbench-240",
    max_num_seqs: int = 16,
    chunk_size: int = 256,
) -> None:
    result = run_jevbench_on_l4.remote(
        model_key=model_key,
        merged_model_relpath=merged_model_relpath,
        tag=tag,
        temperature_cal=temperature_cal,
        temperature_by_type_json=temperature_by_type_json,
        suite=suite,
        max_num_seqs=max_num_seqs,
        chunk_size=chunk_size,
    )
    print(json.dumps(result, indent=2))
