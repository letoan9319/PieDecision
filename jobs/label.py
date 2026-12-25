"""Modal H100! teacher cross-check (32 fixtures) and resumable sharded Parquet labeling."""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import time
from collections import defaultdict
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
    build_run_config_hash,
    compute_cost_summary,
    init_vllm_llm,
    load_causal_lm_for_text,
    load_configs_in_container,
    model_snapshot_dir,
    optional_hf_secrets,
    peak_host_rss_mb,
    prepare_verified_prompt_tokens,
    qwen4_vllm_image,
    qwen38_vllm_image,
    shutdown_vllm_llm,
)

app = modal.App("piedecision-label")


def _extract_vllm_logprobs_for_batch(
    llm: Any,
    prefix_ids_list: list[list[int]],
    token_ids_by_option_list: list[list[int]],
) -> list[tuple[np.ndarray, float]]:
    """Run vLLM offline generation with max_tokens=1 and explicit logprob_token_ids."""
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


def _run_direct_forward_reference(
    snapshot_path: Path,
    model_spec: dict[str, Any],
    prefix_ids_list: list[list[int]],
    token_ids_by_option_list: list[list[int]],
) -> list[tuple[np.ndarray, float]]:
    """Reference Transformers forward pass (batch=1, eval(), inference_mode(), logits_to_keep=1)."""
    import torch

    from piedecision.scoring import extract_vocab_logprobs

    dtype = torch.bfloat16 if model_spec.get("dtype") == "bfloat16" else "auto"
    model = load_causal_lm_for_text(
        snapshot_path,
        dtype=dtype,
        trust_remote_code=bool(model_spec.get("trust_remote_code", False)),
    )
    model.eval()
    results: list[tuple[np.ndarray, float]] = []
    with torch.inference_mode():
        for pids, tids in zip(prefix_ids_list, token_ids_by_option_list, strict=True):
            inp = torch.tensor([pids], dtype=torch.long, device="cuda")
            out = model(input_ids=inp, use_cache=False, logits_to_keep=1)
            last_logits = out.logits[0, -1, :].float().cpu().numpy()
            results.append(extract_vocab_logprobs(last_logits, tids))
    del model
    torch.cuda.empty_cache()
    return results


def _worker_vllm_batch(
    snapshot_str: str,
    vllm_kwargs: dict[str, Any],
    prefix_ids_list: list[list[int]],
    tids_list: list[list[int]],
    batch_one_sequential: bool,
    out_file: str,
) -> None:
    """Isolated spawned subprocess for vLLM scoring so OS reclaims 100% of VRAM on exit."""
    t0 = time.perf_counter()
    llm = init_vllm_llm(Path(snapshot_str), vllm_kwargs)
    load_s = time.perf_counter() - t0
    try:
        if batch_one_sequential:
            scored = [
                _extract_vllm_logprobs_for_batch(llm, [p], [t])[0]
                for p, t in zip(prefix_ids_list, tids_list, strict=True)
            ]
        else:
            scored = _extract_vllm_logprobs_for_batch(llm, prefix_ids_list, tids_list)
        payload = {
            "ok": True,
            "load_seconds": load_s,
            "results": [(lp.tolist(), float(vm)) for lp, vm in scored],
        }
    finally:
        shutdown_vllm_llm(llm)
    Path(out_file).write_text(json.dumps(payload), encoding="utf-8")


def _worker_direct_forward(
    snapshot_str: str,
    model_spec: dict[str, Any],
    prefix_ids_list: list[list[int]],
    tids_list: list[list[int]],
    out_file: str,
) -> None:
    """Isolated spawned subprocess for Transformers direct forward pass."""
    try:
        scored = _run_direct_forward_reference(
            Path(snapshot_str), model_spec, prefix_ids_list, tids_list
        )
        payload: dict[str, Any] = {
            "ok": True,
            "results": [(lp.tolist(), float(vm)) for lp, vm in scored],
        }
    except Exception as exc:
        payload = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    Path(out_file).write_text(json.dumps(payload), encoding="utf-8")


def _run_isolated_worker(target: Any, args: tuple[Any, ...], out_path: Path) -> dict[str, Any]:
    """Run a GPU worker in a non-daemonic spawned process to guarantee complete VRAM release."""
    ctx = mp.get_context("spawn")
    proc = ctx.Process(target=target, args=(*args, str(out_path)), daemon=False)
    proc.start()
    proc.join()
    if out_path.is_file():
        return json.loads(out_path.read_text(encoding="utf-8"))
    return {"ok": False, "error": f"Worker exited with code {proc.exitcode} without writing output"}


def _execute_teacher_job(
    *,
    teacher_key: str,
    mode: str,
    split: str,
    dataset_version: str,
    run_id: str,
    permutations: int,
    second_pass_group_fraction: float,
    shard_size: int,
    max_shards: int | None,
    max_num_seqs: int | None,
    allow_test_locked: bool,
    seed: int,
    memory_mib: int,
) -> dict[str, Any]:
    import torch
    from transformers import AutoTokenizer

    from piedecision.data import (
        chunk_samples,
        is_shard_complete,
        load_dataset_jsonl,
        write_teacher_shard_atomic,
    )
    from piedecision.fixtures import load_v0_fixtures
    from piedecision.prompts import render_prompt
    from piedecision.schema import TeacherLabelRow
    from piedecision.scoring import (
        cross_check_scoring_paths,
        softmax_from_logp,
        total_variation_distance,
    )

    t_container_start = time.perf_counter()
    MODEL_CACHE_VOL.reload()
    DATASETS_VOL.reload()
    RUNS_VOL.reload()

    models_cfg, exp_cfg = load_configs_in_container()
    spec = models_cfg["models"][teacher_key]
    revision = spec["revision"]
    snapshot_path = model_snapshot_dir(teacher_key, revision)
    if not snapshot_path.is_dir():
        raise FileNotFoundError(
            f"Model snapshot missing at {snapshot_path}. Run `modal run jobs/cache_models.py --models {teacher_key}` first."
        )

    tokenizer = AutoTokenizer.from_pretrained(
        str(snapshot_path),
        trust_remote_code=bool(spec.get("trust_remote_code", False)),
    )
    max_prompt_tokens = int(exp_cfg["prompt_contract"]["max_prompt_tokens"])

    vllm_kwargs = dict(spec.get("vllm_args", {}))
    vllm_kwargs.setdefault("trust_remote_code", bool(spec.get("trust_remote_code", False)))
    if max_num_seqs is not None and max_num_seqs > 0:
        vllm_kwargs["max_num_seqs"] = int(max_num_seqs)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    cuda_ver = torch.version.cuda

    if mode == "cross_check":
        fixtures = load_v0_fixtures()
        rendered_list = [
            render_prompt(s.state, s.question, permutation=0, seed=seed, sample_id=s.sample_id)
            for s in fixtures
        ]
        verified_pairs = [
            prepare_verified_prompt_tokens(
                tokenizer, rp, spec, max_prompt_tokens=max_prompt_tokens
            )
            for rp in rendered_list
        ]
        prefix_ids_list = [vp[0].prefix_ids for vp in verified_pairs]
        tids_list = [vp[0].token_ids_by_option for vp in verified_pairs]
        used_thinking_kwargs = verified_pairs[0][1]

        tmp_root = Path("/tmp/piedecision_cc")
        tmp_root.mkdir(parents=True, exist_ok=True)

        # Pass 1: vLLM fast batch in isolated process -> 100% VRAM freed upon exit
        fast_out = _run_isolated_worker(
            _worker_vllm_batch,
            (str(snapshot_path), vllm_kwargs, prefix_ids_list, tids_list, False),
            tmp_root / f"{run_id}_fast.json",
        )
        if not fast_out.get("ok"):
            raise RuntimeError(f"vLLM fast cross-check pass failed: {fast_out.get('error')}")
        load_seconds = float(fast_out["load_seconds"])
        fast_res = [(np.asarray(lp, dtype=np.float32), float(vm)) for lp, vm in fast_out["results"]]

        # Pass 2: Transformers direct forward reference in isolated process -> 100% VRAM freed
        ref_note = "transformers_direct_forward"
        ref_out = _run_isolated_worker(
            _worker_direct_forward,
            (str(snapshot_path), spec, prefix_ids_list, tids_list),
            tmp_root / f"{run_id}_ref.json",
        )
        if ref_out.get("ok"):
            ref_res = [
                (np.asarray(lp, dtype=np.float32), float(vm)) for lp, vm in ref_out["results"]
            ]
        else:
            # Section 5.2 fallback on clean GPU when FP8 offload does not fit Transformers forward
            ref_note = f"vllm_batch1_fallback_due_to: {ref_out.get('error')}"
            b1_out = _run_isolated_worker(
                _worker_vllm_batch,
                (
                    str(snapshot_path),
                    {**vllm_kwargs, "max_num_seqs": 1},
                    prefix_ids_list,
                    tids_list,
                    True,
                ),
                tmp_root / f"{run_id}_ref_b1.json",
            )
            if not b1_out.get("ok"):
                raise RuntimeError(
                    f"Reference fallback failed ({ref_note}): {b1_out.get('error')}"
                )
            ref_res = [
                (np.asarray(lp, dtype=np.float32), float(vm)) for lp, vm in b1_out["results"]
            ]

        fast_probs = [softmax_from_logp(lp, 1.0) for lp, _ in fast_res]
        ref_probs = [softmax_from_logp(lp, 1.0) for lp, _ in ref_res]
        report = cross_check_scoring_paths(
            ref_probs,
            fast_probs,
            max_prob_diff_threshold=float(exp_cfg["scoring"]["cross_check_max_prob_diff"]),
            rank_flip_margin=float(exp_cfg["scoring"]["cross_check_rank_flip_margin"]),
        )
        billable_s = time.perf_counter() - t_container_start
        summary = {
            "mode": "cross_check",
            "teacher_key": teacher_key,
            "revision": revision,
            "run_id": run_id,
            "gpu_name": gpu_name,
            "cuda_version": cuda_ver,
            "used_thinking_kwargs": used_thinking_kwargs,
            "reference_mode": ref_note,
            "load_seconds": round(load_seconds, 2),
            "report": report.__dict__,
            "mean_valid_mass_fast": float(np.mean([vm for _, vm in fast_res])),
            "min_valid_mass_fast": float(np.min([vm for _, vm in fast_res])),
            "cost": compute_cost_summary(
                gpu="H100!",
                cpu=4.0,
                memory_mib=memory_mib,
                billable_seconds=billable_s,
                unique_accepted_decisions=len(fixtures),
            ),
        }
        out_path = Path(RUNS_DIR) / "cross_check" / f"{teacher_key}_{run_id}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        RUNS_VOL.commit()
        return summary

    t_load_start = time.perf_counter()
    llm = init_vllm_llm(snapshot_path, vllm_kwargs)
    load_seconds = time.perf_counter() - t_load_start

    if mode == "smoke":
        # Section 6.2 Step 2: K=2 short, K=8 short, and near-2048-token prompt at batch=1
        fixtures = load_v0_fixtures()
        smoke_k2 = next(
            s for s in fixtures if s.question.type == "choice" and len(s.canonical_option_ids()) == 2
        )
        smoke_k8 = next(
            s for s in fixtures if s.question.type == "choice" and len(s.canonical_option_ids()) == 8
        )

        smoke_results = []
        used_kwargs: dict[str, Any] = {}
        for tag, sample in (("short_k2", smoke_k2), ("short_k8", smoke_k8)):
            rp = render_prompt(
                sample.state, sample.question, permutation=0, seed=seed, sample_id=sample.sample_id
            )
            verified, used_kwargs = prepare_verified_prompt_tokens(
                tokenizer, rp, spec, max_prompt_tokens=max_prompt_tokens
            )
            lp, vm = _extract_vllm_logprobs_for_batch(
                llm, [verified.prefix_ids], [verified.token_ids_by_option]
            )[0]
            smoke_results.append(
                {
                    "tag": tag,
                    "prompt_tokens": len(verified.prefix_ids),
                    "k": len(rp.canonical_option_ids),
                    "valid_mass": round(float(vm), 6),
                    "finite": bool(np.all(np.isfinite(lp))),
                    "probs": [round(float(x), 6) for x in softmax_from_logp(lp, 1.0).tolist()],
                }
            )

        long_state = {
            "message": "Audit log entry for billing dispute. " * 220,
            "core_issue": "Customer charged twice for order 502.",
        }
        rp_long = render_prompt(long_state, smoke_k2.question, permutation=0, sample_id="smoke-long")
        v_long, _ = prepare_verified_prompt_tokens(
            tokenizer, rp_long, spec, max_prompt_tokens=max_prompt_tokens
        )
        lp_long, vm_long = _extract_vllm_logprobs_for_batch(
            llm, [v_long.prefix_ids], [v_long.token_ids_by_option]
        )[0]
        smoke_results.append(
            {
                "tag": "near_ceiling_k2",
                "prompt_tokens": len(v_long.prefix_ids),
                "k": 2,
                "valid_mass": round(float(vm_long), 6),
                "finite": bool(np.all(np.isfinite(lp_long))),
                "probs": [round(float(x), 6) for x in softmax_from_logp(lp_long, 1.0).tolist()],
            }
        )

        billable_s = time.perf_counter() - t_container_start
        summary = {
            "mode": "smoke",
            "teacher_key": teacher_key,
            "revision": revision,
            "run_id": run_id,
            "gpu_name": gpu_name,
            "cuda_version": cuda_ver,
            "used_thinking_kwargs": used_kwargs,
            "load_seconds": round(load_seconds, 2),
            "peak_host_rss_mb": peak_host_rss_mb(),
            "peak_gpu_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 3)
            if torch.cuda.is_available()
            else 0.0,
            "checks": smoke_results,
            "cost": compute_cost_summary(
                gpu="H100!",
                cpu=4.0,
                memory_mib=memory_mib,
                billable_seconds=billable_s,
                unique_accepted_decisions=3,
            ),
        }
        out_path = Path(RUNS_DIR) / "smoke" / f"{teacher_key}_{run_id}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        RUNS_VOL.commit()
        return summary

    # Mode == "label": sharded idempotent Parquet labeling
    if split == "test_locked" and not allow_test_locked:
        raise RuntimeError(
            "Refusing to label test_locked without --allow-test-locked (Section 8.4 holdout lock)."
        )
    if split == "fixtures":
        samples = load_v0_fixtures()
    else:
        ds_path = Path(DATASETS_DIR) / dataset_version / f"{split}.jsonl"
        if not ds_path.is_file():
            raise FileNotFoundError(f"Dataset split not found at {ds_path}")
        samples = load_dataset_jsonl(ds_path)

    run_config = {
        "teacher_key": teacher_key,
        "repo_id": spec["repo_id"],
        "revision": revision,
        "dtype": spec["dtype"],
        "prompt_version": exp_cfg["prompt_contract"]["version"],
        "dataset_version": dataset_version,
        "split": split,
        "permutations": permutations,
        "second_pass_group_fraction": second_pass_group_fraction,
        "seed": seed,
        "vllm_args": vllm_kwargs,
    }
    config_hash = build_run_config_hash(run_config)

    shards = chunk_samples(samples, shard_size)
    if max_shards is not None:
        shards = shards[:max_shards]

    out_dir = Path(RUNS_DIR) / "teacher_labels" / teacher_key / split / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    warn_mass = float(exp_cfg["scoring"]["valid_mass_warn_threshold"])
    warn_tv = float(exp_cfg["scoring"]["tv_warn_threshold"])
    shards_completed = 0
    shards_skipped = 0
    total_passes = 0
    total_unique_decisions = 0
    low_mass_count = 0
    high_tv_count = 0
    low_mass_by_family: dict[str, list[bool]] = defaultdict(list)

    for shard_idx, shard_samples in enumerate(shards):
        # Determine pass plan per sample (deterministic group-level selection for 2nd pass)
        pass_plan: list[tuple[Any, int]] = []
        for s in shard_samples:
            pass_plan.append((s, 0))
            if permutations >= 2:
                include_p1 = True
                if second_pass_group_fraction < 1.0:
                    h_val = int(hashlib.sha256(f"{seed}:{s.group_id}".encode()).hexdigest()[:8], 16)
                    include_p1 = (h_val / 0xFFFFFFFF) < second_pass_group_fraction
                if include_p1:
                    pass_plan.append((s, 1))

        shard_path = out_dir / f"shard_{shard_idx:04d}.parquet"
        if is_shard_complete(
            shard_path,
            expected_count=len(pass_plan),
            expected_config_hash=config_hash,
        ):
            shards_skipped += 1
            continue

        rendered_items = [
            render_prompt(s.state, s.question, permutation=perm, seed=seed, sample_id=s.sample_id)
            for s, perm in pass_plan
        ]
        verified_items = [
            prepare_verified_prompt_tokens(
                tokenizer, rp, spec, max_prompt_tokens=max_prompt_tokens
            )[0]
            for rp in rendered_items
        ]
        scored = _extract_vllm_logprobs_for_batch(
            llm,
            [v.prefix_ids for v in verified_items],
            [v.token_ids_by_option for v in verified_items],
        )

        rows: list[TeacherLabelRow] = []
        probs_by_sample: dict[str, list[np.ndarray]] = defaultdict(list)
        for (sample, perm), rp, (canonical_lp, vm) in zip(
            pass_plan, rendered_items, scored, strict=True
        ):
            rows.append(
                TeacherLabelRow(
                    sample_id=sample.sample_id,
                    group_id=sample.group_id,
                    split=sample.split,
                    schema_id=sample.schema_id,
                    kind=sample.question.type,
                    option_ids=rp.canonical_option_ids,
                    codes_by_option=rp.codes_by_option,
                    logp_vocab=[float(x) for x in canonical_lp.tolist()],
                    valid_mass=float(vm),
                    gold_id=sample.gold_id,
                    gold_source=sample.gold_source,
                    teacher_run_id=run_id,
                    permutation=perm,
                    prompt_hash=rp.prompt_hash,
                )
            )
            is_low = vm < warn_mass
            low_mass_by_family[sample.schema_family].append(is_low)
            if is_low:
                low_mass_count += 1
            probs_by_sample[sample.sample_id].append(softmax_from_logp(canonical_lp, 1.0))

        for prob_list in probs_by_sample.values():
            if len(prob_list) >= 2 and total_variation_distance(prob_list[0], prob_list[1]) > warn_tv:
                high_tv_count += 1

        write_teacher_shard_atomic(
            rows,
            shard_path,
            config_hash=config_hash,
            metadata={"shard_idx": shard_idx, "teacher_key": teacher_key, "split": split},
        )
        RUNS_VOL.commit()
        shards_completed += 1
        total_passes += len(rows)
        total_unique_decisions += len(shard_samples)

    peak_rss_mb = peak_host_rss_mb()
    peak_vram_gb = (
        torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    )
    billable_s = time.perf_counter() - t_container_start
    family_alerts = {
        fam: round(sum(flags) / len(flags), 4)
        for fam, flags in low_mass_by_family.items()
        if flags and (sum(flags) / len(flags)) > float(exp_cfg["scoring"]["max_low_mass_fraction_per_group"])
    }

    run_summary = {
        "mode": "label",
        "run_config": run_config,
        "config_hash": config_hash,
        "gpu_name": gpu_name,
        "cuda_version": cuda_ver,
        "load_seconds": round(load_seconds, 2),
        "shards_completed": shards_completed,
        "shards_skipped": shards_skipped,
        "total_scoring_passes": total_passes,
        "unique_decisions_scored": total_unique_decisions,
        "low_valid_mass_passes": low_mass_count,
        "high_tv_pairs": high_tv_count,
        "low_mass_family_alerts": family_alerts,
        "peak_host_rss_mb": round(peak_rss_mb, 1),
        "peak_gpu_vram_gib": round(peak_vram_gb, 3),
        "cost": compute_cost_summary(
            gpu="H100!",
            cpu=4.0,
            memory_mib=memory_mib,
            billable_seconds=billable_s,
            unique_accepted_decisions=max(total_unique_decisions, 1),
        ),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
    RUNS_VOL.commit()
    return run_summary


@app.function(
    image=qwen38_vllm_image(),
    gpu="H100!",
    cpu=4.0,
    memory=65536,
    min_containers=0,
    max_containers=1,
    startup_timeout=900,
    timeout=3600,
    secrets=optional_hf_secrets(),
    volumes={
        MODEL_CACHE_DIR: MODEL_CACHE_VOL.read_only(),
        DATASETS_DIR: DATASETS_VOL.read_only(),
        RUNS_DIR: RUNS_VOL,
    },
)
def run_qwen38_teacher(
    mode: str = "cross_check",
    split: str = "fixtures",
    dataset_version: str = "v0",
    run_id: str = "t38-v0-01",
    permutations: int = 2,
    second_pass_group_fraction: float = 1.0,
    shard_size: int = 500,
    max_shards: int | None = None,
    max_num_seqs: int | None = None,
    allow_test_locked: bool = False,
    seed: int = 17,
) -> dict[str, Any]:
    return _execute_teacher_job(
        teacher_key="qwen38_27b",
        mode=mode,
        split=split,
        dataset_version=dataset_version,
        run_id=run_id,
        permutations=permutations,
        second_pass_group_fraction=second_pass_group_fraction,
        shard_size=shard_size,
        max_shards=max_shards,
        max_num_seqs=max_num_seqs,
        allow_test_locked=allow_test_locked,
        seed=seed,
        memory_mib=65536,
    )


@app.function(
    image=qwen4_vllm_image(),
    gpu="H100!",
    cpu=4.0,
    memory=98304,
    min_containers=0,
    max_containers=1,
    startup_timeout=900,
    timeout=3600,
    secrets=optional_hf_secrets(),
    volumes={
        MODEL_CACHE_DIR: MODEL_CACHE_VOL.read_only(),
        DATASETS_DIR: DATASETS_VOL.read_only(),
        RUNS_DIR: RUNS_VOL,
    },
)
def run_qwen4_teacher(
    mode: str = "cross_check",
    split: str = "fixtures",
    dataset_version: str = "v0",
    run_id: str = "t4-v0-01",
    permutations: int = 2,
    second_pass_group_fraction: float = 1.0,
    shard_size: int = 500,
    max_shards: int | None = None,
    max_num_seqs: int | None = None,
    allow_test_locked: bool = False,
    seed: int = 17,
) -> dict[str, Any]:
    return _execute_teacher_job(
        teacher_key="qwen4_35b_a3b_fp8",
        mode=mode,
        split=split,
        dataset_version=dataset_version,
        run_id=run_id,
        permutations=permutations,
        second_pass_group_fraction=second_pass_group_fraction,
        shard_size=shard_size,
        max_shards=max_shards,
        max_num_seqs=max_num_seqs,
        allow_test_locked=allow_test_locked,
        seed=seed,
        memory_mib=98304,
    )


@app.local_entrypoint()
def main(
    teacher: str = "qwen38_27b",
    mode: str = "cross_check",
    split: str = "fixtures",
    dataset_version: str = "v0",
    run_id: str = "pilot-01",
    permutations: int = 2,
    second_pass_group_fraction: float = 1.0,
    shard_size: int = 500,
    max_shards: int = 0,
    max_num_seqs: int = 0,
    allow_test_locked: bool = False,
    seed: int = 17,
) -> None:
    """CLI entrypoint: e.g. `modal run jobs/label.py --teacher qwen38_27b --mode label --dataset-version v1 --split train_pilot`."""
    shard_cap = max_shards if max_shards > 0 else None
    seq_cap = max_num_seqs if max_num_seqs > 0 else None
    fn = run_qwen38_teacher if teacher == "qwen38_27b" else run_qwen4_teacher
    result = fn.remote(
        mode=mode,
        split=split,
        dataset_version=dataset_version,
        run_id=run_id,
        permutations=permutations,
        second_pass_group_fraction=second_pass_group_fraction,
        shard_size=shard_size,
        max_shards=shard_cap,
        max_num_seqs=seq_cap,
        allow_test_locked=allow_test_locked,
        seed=seed,
    )
    print(json.dumps(result, indent=2))
