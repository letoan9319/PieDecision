"""Modal NVIDIA L4 evaluator for TypeSafe AI EvalSafe (`typesafeAI/evalsafe-customer-service`)."""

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
    load_configs_in_container,
    model_snapshot_dir,
    optional_hf_secrets,
    peak_host_rss_mb,
    qwen38_vllm_image,
    render_chat_prefix_no_thinking,
    shutdown_vllm_llm,
)

app = modal.App("piedecision-evalsafe")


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
    image=qwen38_vllm_image(),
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
def run_evalsafe_on_l4(
    *,
    model_key: str = "qwen35_4b",
    merged_model_relpath: str = "merged/standard_4b_v1",
    tag: str = "standard_4b_v1",
    dataset_repo: str = "typesafeAI/evalsafe-customer-service",
    temperature_cal: float = 1.0,
    temperature_by_type_json: str = "",
    max_num_seqs: int = 16,
    chunk_size: int = 256,
) -> dict[str, Any]:
    """Score all 3,287 questions of EvalSafe Customer Service on Modal L4 via vLLM prefix caching."""
    import pyarrow.parquet as pq
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    from piedecision.evalsafe_eval import (
        EXTENDED_CODES,
        compute_evalsafe_metrics,
        evalsafe_row_to_rendered_prompt,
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

    p_q = hf_hub_download(dataset_repo, "data/questions.parquet", repo_type="dataset")
    rows = pq.read_table(p_q).to_pylist()
    # Group by (case_id, state_json) to maximize vLLM Automatic Prefix Caching hit rate
    rows.sort(key=lambda r: (str(r["case_id"]), str(r["state_json"]), str(r["question_instance_id"])))
    rendered = [evalsafe_row_to_rendered_prompt(r) for r in rows]
    print(f"[evalsafe-l4] tag={tag} rows={len(rows)} model={snapshot_path}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        str(snapshot_path),
        trust_remote_code=bool(spec.get("trust_remote_code", False)),
    )
    max_prompt_tokens = int(exp_cfg["prompt_contract"]["max_prompt_tokens"])

    def encode_fn(txt: str) -> list[int]:
        return list(tokenizer.encode(txt, add_special_tokens=False))

    code_map = {c: encode_fn(c)[0] for c in EXTENDED_CODES}
    first_prefix, used_thinking_kwargs = render_chat_prefix_no_thinking(
        tokenizer, rendered[0].user_prompt, spec
    )
    fast_newline_verified = False
    if first_prefix.endswith("\n"):
        v0 = verify_option_code_tokens(
            prefix_text=first_prefix,
            codes_by_option=rendered[0].codes_by_option,
            encode_fn=encode_fn,
            max_prompt_tokens=max_prompt_tokens,
        )
        fast_newline_verified = all(
            v0.code_to_token_id[c] == code_map[c] for c in rendered[0].codes_by_option
        )

    prefix_ids_list: list[list[int]] = []
    tids_list: list[list[int]] = []
    max_tok_seen = 0
    for rp in rendered:
        prefix_text = str(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": rp.user_prompt}],
                tokenize=False,
                add_generation_prompt=True,
                **used_thinking_kwargs,
            )
        )
        if fast_newline_verified and prefix_text.endswith("\n"):
            pids = encode_fn(prefix_text)
            if len(pids) > max_prompt_tokens:
                raise RuntimeError(f"EvalSafe prompt exceeded max_prompt_tokens={max_prompt_tokens}: {len(pids)}")
            tids = [code_map[c] for c in rp.codes_by_option]
        else:
            v = verify_option_code_tokens(
                prefix_text=prefix_text,
                codes_by_option=rp.codes_by_option,
                encode_fn=encode_fn,
                max_prompt_tokens=max_prompt_tokens,
            )
            pids = v.prefix_ids
            tids = v.token_ids_by_option
        max_tok_seen = max(max_tok_seen, len(pids))
        prefix_ids_list.append(pids)
        tids_list.append(tids)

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

    t_inf0 = time.perf_counter()
    score_by_id: dict[str, ScoringResult] = {}
    valid_masses: list[float] = []
    try:
        total = len(rows)
        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            chunk_res = _extract_vllm_logprobs_chunk(
                llm,
                prefix_ids_list[start:end],
                tids_list[start:end],
            )
            for row, (lp, vm) in zip(rows[start:end], chunk_res, strict=True):
                qid = str(row["question_instance_id"])
                score_by_id[qid] = ScoringResult(logp_vocab=lp, valid_mass=vm)
                valid_masses.append(vm)
    finally:
        shutdown_vllm_llm(llm)
    t_inf = time.perf_counter() - t_inf0

    t_by_type = json.loads(temperature_by_type_json) if temperature_by_type_json else None
    enriched_rows = [
        {**r, "canonical_option_ids": rp.canonical_option_ids}
        for r, rp in zip(rows, rendered, strict=True)
    ]
    metrics_cal = compute_evalsafe_metrics(
        enriched_rows,
        score_by_id,
        temperature_cal=temperature_cal,
        temperature_by_type=t_by_type,
    )
    metrics_t1 = compute_evalsafe_metrics(
        enriched_rows,
        score_by_id,
        temperature_cal=1.0,
    )

    out_dir = Path(RUNS_DIR) / "evalsafe" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_dir / "question_scores.jsonl.gz", "wt", encoding="utf-8") as fh:
        for row, rp in zip(rows, rendered, strict=True):
            qid = str(row["question_instance_id"])
            sr = score_by_id[qid]
            fh.write(
                json.dumps(
                    {
                        "question_instance_id": qid,
                        "case_id": row["case_id"],
                        "node_id": row["node_id"],
                        "question_id": row["question_id"],
                        "kind": row["kind"],
                        "canonical_option_ids": rp.canonical_option_ids,
                        "logp_vocab": [round(float(x), 6) for x in sr.logp_vocab.tolist()],
                        "valid_mass": round(float(sr.valid_mass), 6),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    billable_s = time.perf_counter() - t_start
    vm_arr = np.asarray(valid_masses, dtype=np.float64)
    summary = {
        "tag": tag,
        "dataset_repo": dataset_repo,
        "model_key": model_key,
        "merged_model_relpath": merged_model_relpath or None,
        "temperature_cal": temperature_cal,
        "temperature_by_type": t_by_type,
        "num_questions": len(rows),
        "max_prompt_tokens": max_tok_seen,
        "gpu_actual": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "peak_host_rss_mb": peak_host_rss_mb(),
        "valid_mass_stats": {
            "mean": round(float(np.mean(vm_arr)), 5),
            "p05": round(float(np.percentile(vm_arr, 5)), 5),
            "min": round(float(np.min(vm_arr)), 5),
            "below_0_80": int(np.sum(vm_arr < 0.80)),
        },
        "timings_seconds": {
            "vllm_load": round(load_s, 1),
            "vllm_score": round(t_inf, 1),
            "questions_per_sec": round(len(rows) / max(t_inf, 1e-6), 2),
            "total": round(billable_s, 1),
        },
        "metrics_calibrated": metrics_cal,
        "metrics_t1": metrics_t1,
        "cost": compute_cost_summary(
            gpu="L4",
            cpu=4.0,
            memory_mib=32768,
            billable_seconds=billable_s,
            unique_accepted_decisions=len(rows),
        ),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    RUNS_VOL.commit()
    return summary


@app.local_entrypoint()
def main(
    model_key: str = "qwen35_4b",
    merged_model_relpath: str = "merged/standard_4b_v1",
    tag: str = "standard_4b_v1",
    temperature_cal: float = 0.6623,
    temperature_by_type_json: str = "",
    max_num_seqs: int = 16,
) -> None:
    res = run_evalsafe_on_l4.remote(
        model_key=model_key,
        merged_model_relpath=merged_model_relpath,
        tag=tag,
        temperature_cal=temperature_cal,
        temperature_by_type_json=temperature_by_type_json,
        max_num_seqs=max_num_seqs,
    )
    print(json.dumps(res, indent=2))
