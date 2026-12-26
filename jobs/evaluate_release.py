"""Modal release evaluation job: score dev/cal_fit/policy, merge LoRA to BF16, and guarded test_locked eval."""

from __future__ import annotations

import json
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

app = modal.App("piedecision-release")


def _score_split_with_model(
    model: Any,
    tokenizer: Any,
    spec: dict[str, Any],
    samples: list[Any],
    *,
    permutations: int,
    max_prompt_tokens: int,
    batch_size: int,
    seed: int,
) -> list[dict[str, Any]]:
    import torch

    from piedecision.dataset_v1 import DEV_NOVEL_SCHEMA_FAMILIES
    from piedecision.prompts import render_prompt
    from piedecision.scoring import softmax_from_logp

    items: list[tuple[Any, int, Any, Any]] = []
    for s in samples:
        for perm in range(permutations):
            rp = render_prompt(s.state, s.question, permutation=perm, seed=seed, sample_id=s.sample_id)
            v, _ = prepare_verified_prompt_tokens(
                tokenizer, rp, spec, max_prompt_tokens=max_prompt_tokens
            )
            items.append((s, perm, rp, v))

    order = sorted(range(len(items)), key=lambda i: len(items[i][3].prefix_ids))
    rows_by_idx: list[dict[str, Any] | None] = [None] * len(items)
    pad_id = int(tokenizer.pad_token_id)

    model.eval()
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = getattr(inner, "model", None)
    lm_head = getattr(inner, "lm_head", None)
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            idxs = order[start : start + batch_size]
            chunk = [items[i] for i in idxs]
            max_len = max(len(v.prefix_ids) for _, _, _, v in chunk)
            padded = [v.prefix_ids + [pad_id] * (max_len - len(v.prefix_ids)) for _, _, _, v in chunk]
            attn = [[1] * len(v.prefix_ids) + [0] * (max_len - len(v.prefix_ids)) for _, _, _, v in chunk]
            last_pos = [len(v.prefix_ids) - 1 for _, _, _, v in chunk]
            inp = torch.tensor(padded, dtype=torch.long, device="cuda")
            am = torch.tensor(attn, dtype=torch.long, device="cuda")
            lp_t = torch.tensor(last_pos, dtype=torch.long, device="cuda")
            bsz_idx = torch.arange(len(chunk), device="cuda")
            if backbone is not None and lm_head is not None:
                out = backbone(input_ids=inp, attention_mask=am, use_cache=False)
                last_logits = lm_head(out.last_hidden_state[bsz_idx, lp_t, :]).float()
            else:
                out = model(input_ids=inp, attention_mask=am, use_cache=False)
                last_logits = out.logits[bsz_idx, lp_t, :].float()
            lse = torch.logsumexp(last_logits, dim=-1)
            for row_i, (orig_idx, (s, perm, rp, v)) in enumerate(zip(idxs, chunk, strict=True)):
                tids = torch.tensor(v.token_ids_by_option, dtype=torch.long, device="cuda")
                ell = (last_logits[row_i, tids] - lse[row_i]).cpu().numpy()
                vm = float(np.exp(np.logaddexp.reduce(ell)))
                probs = softmax_from_logp(ell, temperature=1.0)
                level_vals = (
                    [float(lv.value) for lv in s.question.levels]
                    if s.question.type == "score"
                    else None
                )
                rows_by_idx[orig_idx] = {
                    "sample_id": s.sample_id,
                    "group_id": s.group_id,
                    "split": s.split,
                    "permutation": perm,
                    "schema_family": s.schema_family,
                    "is_novel": s.schema_family in DEV_NOVEL_SCHEMA_FAMILIES,
                    "test_slice": s.metadata.get("test_slice"),
                    "kind": s.question.type,
                    "state_lang": s.state_lang,
                    "option_ids": rp.canonical_option_ids,
                    "probs": [float(x) for x in probs.tolist()],
                    "logp_canonical": [float(x) for x in ell.tolist()],
                    "gold_id": str(s.gold_id),
                    "level_values": level_vals,
                    "valid_mass": vm,
                }
    return [r for r in rows_by_idx if r is not None]


def _write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


@app.function(
    image=train_qwen35_image(),
    gpu="H100!",
    cpu=4.0,
    memory=65536,
    min_containers=0,
    max_containers=1,
    startup_timeout=900,
    timeout=3600,
    secrets=optional_hf_secrets(),
    volumes={
        MODEL_CACHE_DIR: MODEL_CACHE_VOL,
        DATASETS_DIR: DATASETS_VOL.read_only(),
        RUNS_DIR: RUNS_VOL,
    },
)
def run_release_job(
    student_key: str,
    adapter_relpath: str,
    release_tag: str,
    mode: str = "score_and_merge",
    dataset_version: str = "v1_1",
    eval_batch_size: int = 32,
    seed: int = 17,
    confirm_test_locked: bool = False,
) -> dict[str, Any]:
    """Score release splits (dev 2-perm, cal_fit, policy), merge LoRA to BF16, or run guarded test_locked."""
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    from piedecision.data import load_dataset_jsonl

    if mode == "eval_test_locked" and not confirm_test_locked:
        raise RuntimeError(
            "Refusing to evaluate test_locked without --confirm-test-locked (Section 8.4 holdout lock)."
        )

    t0 = time.perf_counter()
    MODEL_CACHE_VOL.reload()
    DATASETS_VOL.reload()
    RUNS_VOL.reload()

    models_cfg, exp_cfg = load_configs_in_container()
    spec = models_cfg["models"][student_key]
    snapshot_path = model_snapshot_dir(student_key, spec["revision"])
    adapter_path = Path(RUNS_DIR) / adapter_relpath
    if not adapter_path.is_dir():
        raise FileNotFoundError(f"Adapter directory missing at {adapter_path}")

    max_prompt_tokens = int(exp_cfg["prompt_contract"]["max_prompt_tokens"])
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot_path))
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    base_model = load_causal_lm_for_text(
        snapshot_path,
        dtype=torch.bfloat16,
        trust_remote_code=bool(spec.get("trust_remote_code", False)),
    )
    model = PeftModel.from_pretrained(base_model, str(adapter_path))
    model.eval()

    out_dir = Path(RUNS_DIR) / "release" / release_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "mode": mode,
        "release_tag": release_tag,
        "student_key": student_key,
        "adapter_relpath": adapter_relpath,
        "dataset_version": dataset_version,
    }
    total_scored = 0

    if mode in ("score_splits", "score_and_merge"):
        split_specs = [("dev", 2), ("cal_fit", 1), ("policy", 1)]
        for extra_name in ("dev_ext", "cal_fit_ext"):
            if (Path(DATASETS_DIR) / dataset_version / f"{extra_name}.jsonl").is_file():
                split_specs.append((extra_name, 1))
        for split_name, perms in split_specs:
            samples = load_dataset_jsonl(Path(DATASETS_DIR) / dataset_version / f"{split_name}.jsonl")
            print(f"[release] scoring {split_name} (n={len(samples)}, perms={perms})...", flush=True)
            rows = _score_split_with_model(
                model,
                tokenizer,
                spec,
                samples,
                permutations=perms,
                max_prompt_tokens=max_prompt_tokens,
                batch_size=eval_batch_size,
                seed=seed,
            )
            _write_jsonl(rows, out_dir / f"{split_name}_preds.jsonl")
            summary[f"{split_name}_rows"] = len(rows)
            total_scored += len(samples)

    if mode in ("merge_adapter", "score_and_merge"):
        merged_rel = f"merged/{release_tag}"
        merged_dir = Path(MODEL_CACHE_DIR) / merged_rel
        merged_dir.mkdir(parents=True, exist_ok=True)
        print(f"[release] merging LoRA adapter to {merged_dir}...", flush=True)
        merged = model.merge_and_unload()
        merged.save_pretrained(str(merged_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(merged_dir))
        MODEL_CACHE_VOL.commit()
        summary["merged_model_relpath"] = merged_rel

    if mode == "eval_test_locked":
        samples = load_dataset_jsonl(Path(DATASETS_DIR) / dataset_version / "test_locked.jsonl")
        rows = _score_split_with_model(
            model,
            tokenizer,
            spec,
            samples,
            permutations=2,
            max_prompt_tokens=max_prompt_tokens,
            batch_size=eval_batch_size,
            seed=seed,
        )
        _write_jsonl(rows, out_dir / "test_locked_preds.jsonl")
        summary["test_locked_rows"] = len(rows)
        total_scored += len(samples)

    billable_s = time.perf_counter() - t0
    summary["cost"] = compute_cost_summary(
        gpu="H100!",
        cpu=4.0,
        memory_mib=65536,
        billable_seconds=billable_s,
        unique_accepted_decisions=max(total_scored, 1),
    )
    (out_dir / f"{mode}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    RUNS_VOL.commit()
    return summary


@app.local_entrypoint()
def main(
    student: str = "qwen35_4b",
    adapter_relpath: str = "",
    release_tag: str = "standard_4b_v1_1",
    mode: str = "score_and_merge",
    dataset_version: str = "v1_1",
    eval_batch_size: int = 32,
    seed: int = 17,
    confirm_test_locked: bool = False,
) -> None:
    """CLI entrypoint for release scoring, LoRA merging, and guarded test_locked evaluation."""
    res = run_release_job.remote(
        student_key=student,
        adapter_relpath=adapter_relpath,
        release_tag=release_tag,
        mode=mode,
        dataset_version=dataset_version,
        eval_batch_size=eval_batch_size,
        seed=seed,
        confirm_test_locked=confirm_test_locked,
    )
    print(json.dumps(res, indent=2))
