"""Modal hardware throughput, latency (p50/p95/p99), VRAM, and USD/1k decision benchmark."""

from __future__ import annotations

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
    load_configs_in_container,
    model_snapshot_dir,
    optional_hf_secrets,
    peak_host_rss_mb,
    prepare_verified_prompt_tokens,
    teacher_vllm_image,
)

app = modal.App("piedecision-benchmark")


def _run_benchmark_impl(
    *,
    model_key: str,
    merged_model_relpath: str,
    gpu_label: str,
    memory_mib: int,
    warmup_requests: int,
    batch_sizes: list[int],
    target_lengths: list[int],
    repeats: int,
    run_id: str,
) -> dict[str, Any]:
    import torch
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    from piedecision.prompts import render_prompt
    from piedecision.schema import ChoiceOption, ChoiceQuestion

    t_container_start = time.perf_counter()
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
        raise FileNotFoundError(f"Model directory missing at {snapshot_path}.")

    tokenizer = AutoTokenizer.from_pretrained(
        str(snapshot_path),
        trust_remote_code=bool(spec.get("trust_remote_code", False)),
    )
    vllm_kwargs = dict(spec.get("vllm_args", {}))
    vllm_kwargs.setdefault("trust_remote_code", bool(spec.get("trust_remote_code", False)))
    vllm_kwargs["max_num_seqs"] = max(batch_sizes)
    cfg_file = snapshot_path / "config.json"
    if cfg_file.is_file():
        saved_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        if saved_cfg.get("model_type") == "qwen3_5_text":
            vllm_kwargs.pop("language_model_only", None)

    t_load0 = time.perf_counter()
    llm = init_vllm_llm(snapshot_path, vllm_kwargs)
    cold_load_seconds = time.perf_counter() - t_load0

    max_prompt_tokens = int(exp_cfg["prompt_contract"]["max_prompt_tokens"])
    base_q = ChoiceQuestion(
        type="choice",
        instructions="Which team should handle this customer request?",
        options=[
            ChoiceOption(id="pay", description="Payments, duplicate charges, invoices"),
            ChoiceOption(id="ship", description="Shipping delays, lost packages"),
            ChoiceOption(id="sec", description="Account security, unauthorized access"),
            ChoiceOption(id="other", description="General inquiry outside the above"),
        ],
    )

    def make_prompt_of_approx_tokens(target_tok: int) -> tuple[list[int], list[int]]:
        filler = "Order status audit line for customer ticket processing. "
        lo, hi = 1, 400
        best_pair: tuple[list[int], list[int]] | None = None
        while lo <= hi:
            mid = (lo + hi) // 2
            rp = render_prompt({"payload": filler * mid}, base_q, permutation=0, sample_id="bench")
            try:
                verified, _ = prepare_verified_prompt_tokens(
                    tokenizer, rp, spec, max_prompt_tokens=max_prompt_tokens
                )
            except Exception:
                hi = mid - 1
                continue
            best_pair = (verified.prefix_ids, verified.token_ids_by_option)
            if len(verified.prefix_ids) < target_tok:
                lo = mid + 1
            else:
                hi = mid - 1
        assert best_pair is not None
        return best_pair

    # Warm-up >= 20 requests before measuring steady-state throughput (Section 6.2)
    warm_pids, warm_tids = make_prompt_of_approx_tokens(256)
    warm_params = SamplingParams(max_tokens=1, temperature=0.0, logprob_token_ids=warm_tids)
    llm.generate(
        [TokensPrompt(prompt_token_ids=warm_pids) for _ in range(warmup_requests)],
        sampling_params=warm_params,
        use_tqdm=False,
    )

    cells: list[dict[str, Any]] = []
    total_decisions = 0
    for target_len in target_lengths:
        pids, tids = make_prompt_of_approx_tokens(min(target_len, max_prompt_tokens - 16))
        actual_tokens = len(pids)
        sp = SamplingParams(max_tokens=1, temperature=0.0, logprob_token_ids=tids)

        for bsz in batch_sizes:
            batch_prompts = [TokensPrompt(prompt_token_ids=pids) for _ in range(bsz)]
            latencies_ms: list[float] = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                llm.generate(batch_prompts, sampling_params=sp, use_tqdm=False)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                total_decisions += bsz

            total_s = sum(latencies_ms) / 1000.0
            decisions_per_s = (bsz * repeats) / total_s
            prompt_tokens_per_s = decisions_per_s * actual_tokens
            cells.append(
                {
                    "target_length": target_len,
                    "actual_prompt_tokens": actual_tokens,
                    "batch_size": bsz,
                    "repeats": repeats,
                    "p50_ms": float(np.percentile(latencies_ms, 50)),
                    "p95_ms": float(np.percentile(latencies_ms, 95)),
                    "p99_ms": float(np.percentile(latencies_ms, 99)),
                    "decisions_per_sec": round(decisions_per_s, 2),
                    "prompt_tokens_per_sec": round(prompt_tokens_per_s, 1),
                }
            )

    billable_s = time.perf_counter() - t_container_start
    result = {
        "model_key": model_key,
        "merged_model_relpath": merged_model_relpath or None,
        "revision": spec["revision"],
        "gpu_requested": gpu_label,
        "gpu_actual": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "cuda_version": torch.version.cuda,
        "cold_load_seconds": round(cold_load_seconds, 2),
        "peak_host_rss_mb": peak_host_rss_mb(),
        "peak_gpu_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        if torch.cuda.is_available()
        else 0.0,
        "cells": cells,
        "cost": compute_cost_summary(
            gpu=gpu_label,
            cpu=4.0,
            memory_mib=memory_mib,
            billable_seconds=billable_s,
            unique_accepted_decisions=max(total_decisions, 1),
        ),
    }
    out_path = Path(RUNS_DIR) / "benchmarks" / f"{model_key}_{gpu_label.rstrip('!')}_{run_id}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    RUNS_VOL.commit()
    return result


@app.function(
    image=teacher_vllm_image(),
    gpu="H100!",
    cpu=4.0,
    memory=65536,
    min_containers=0,
    max_containers=1,
    startup_timeout=900,
    timeout=3600,
    secrets=optional_hf_secrets(),
    volumes={MODEL_CACHE_DIR: MODEL_CACHE_VOL.read_only(), RUNS_DIR: RUNS_VOL},
)
def benchmark_on_h100(
    model_key: str = "qwen38_27b",
    merged_model_relpath: str = "",
    warmup_requests: int = 20,
    repeats: int = 5,
    run_id: str = "bench-01",
) -> dict[str, Any]:
    return _run_benchmark_impl(
        model_key=model_key,
        merged_model_relpath=merged_model_relpath,
        gpu_label="H100!",
        memory_mib=65536,
        warmup_requests=warmup_requests,
        batch_sizes=[1, 4, 8, 16],
        target_lengths=[128, 512, 1024, 2000],
        repeats=repeats,
        run_id=run_id,
    )


@app.function(
    image=teacher_vllm_image(),
    gpu="L4",
    cpu=4.0,
    memory=32768,
    min_containers=0,
    max_containers=1,
    startup_timeout=900,
    timeout=3600,
    secrets=optional_hf_secrets(),
    volumes={MODEL_CACHE_DIR: MODEL_CACHE_VOL.read_only(), RUNS_DIR: RUNS_VOL},
)
def benchmark_student_on_l4(
    model_key: str = "qwen35_0_8b",
    merged_model_relpath: str = "",
    warmup_requests: int = 20,
    repeats: int = 5,
    run_id: str = "bench-l4-01",
) -> dict[str, Any]:
    return _run_benchmark_impl(
        model_key=model_key,
        merged_model_relpath=merged_model_relpath,
        gpu_label="L4",
        memory_mib=32768,
        warmup_requests=warmup_requests,
        batch_sizes=[1, 4, 8, 16],
        target_lengths=[128, 512, 1024, 2000],
        repeats=repeats,
        run_id=run_id,
    )


@app.local_entrypoint()
def main(
    model: str = "qwen38_27b",
    merged_model_relpath: str = "",
    gpu: str = "H100",
    warmup_requests: int = 20,
    repeats: int = 5,
    run_id: str = "bench-01",
) -> None:
    """CLI entrypoint: e.g. `modal run jobs/benchmark.py --model qwen35_4b --merged-model-relpath merged/standard_4b --gpu L4`."""
    if gpu.upper().startswith("L4"):
        res = benchmark_student_on_l4.remote(
            model_key=model,
            merged_model_relpath=merged_model_relpath,
            warmup_requests=warmup_requests,
            repeats=repeats,
            run_id=run_id,
        )
    else:
        res = benchmark_on_h100.remote(
            model_key=model,
            merged_model_relpath=merged_model_relpath,
            warmup_requests=warmup_requests,
            repeats=repeats,
            run_id=run_id,
        )
    print(json.dumps(res, indent=2))
