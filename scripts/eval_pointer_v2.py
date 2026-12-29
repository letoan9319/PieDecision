"""Portable evaluator for PieDecision v2-Pointer (`p2-v1`) on v1/dev, JevBench, and EvalSafe.

Evaluates a saved `PieDecisionPointerModel` checkpoint with `truncate_state=True` and exports:
- `dev/<tag>/summary.json` & `predictions.jsonl.gz` (6-cell & novel-family NLL, accuracy, Brier, MAE)
- `jevbench/<tag>/prompt_scores.jsonl.gz` (dual-hash compatible with `scripts/analyze_jevbench.py`
  and `$0`-GPU offline cross-version cascades `0.8B-v2-pointer -> 4B-v1.3`)
- `evalsafe/<tag>/question_scores.jsonl.gz` (compatible with `scripts/analyze_evalsafe.py`)
- Batch latency telemetry (`p50_ms`, `p95_ms`, `decisions_per_sec`) in every `summary.json`.
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scripts.colab_train_student import load_samples_and_inline_teachers

from piedecision.calibrate import fit_temperature
from piedecision.dataset_v1 import DEV_NOVEL_SCHEMA_FAMILIES
from piedecision.evalsafe_eval import compute_evalsafe_metrics
from piedecision.evaluate import PredictionRecord, compute_six_cell_nll
from piedecision.jevbench_eval import (
    compute_jevbench_gold_metrics,
    render_jevbench_prompt,
    scoring_result_to_jevbench_answer,
)
from piedecision.pointer_prompts import (
    DEFAULT_POINTER_MAX_PROMPT_TOKENS,
    POINTER_PROMPT_VERSION,
    PointerPrompt,
    evalsafe_row_to_pointer_prompt,
    render_jevbench_pointer_prompt,
    render_pointer_prompt,
)
from piedecision.pointer_serve import PointerScoringBackend
from piedecision.schema import PieDecisionError
from piedecision.scoring import softmax_from_logp
from piedecision.serve import ScoringResult
from piedecision.systemone import render_systemone_prompt
from piedecision.tpu_utils import (
    DEFAULT_TPU_K_BUCKETS,
    DEFAULT_TPU_SEQ_BUCKETS,
    AcceleratorPreference,
    detect_accelerator,
    parse_int_buckets,
    synchronize_accelerator,
)

DEFAULT_DEV_JSONL = Path("data/exports/v1_3_bundle/datasets/v1_3/dev.jsonl")
DEFAULT_CAL_FIT_JSONL = Path("data/exports/v1_3_bundle/datasets/v1_3/cal_fit_v13.jsonl")
MAX_A1_COMPAT_OPTIONS = 26


@dataclass(frozen=True)
class UniqueJevBenchPointerPrompt:
    """One unique `(state, question)` rendered under `p2-v1` with dual-hash compatibility."""

    pointer_prompt_hash: str
    compat_a1_prompt_hash: str
    state_hash: str
    question_type: str
    pointer_prompt: PointerPrompt


def compute_compat_a1_prompt_hash(
    state: Any,
    q: Mapping[str, Any],
    pointer_prompt: PointerPrompt,
    *,
    question_key: str = "",
) -> str:
    """Compute canonical `a1-v1` prompt_hash when `K <= 26`, else fall back to `p2-v1` hash."""
    if len(pointer_prompt.canonical_option_ids) > MAX_A1_COMPAT_OPTIONS:
        return pointer_prompt.prompt_hash
    try:
        return render_jevbench_prompt(state, q, question_key=question_key).prompt_hash
    except ValueError:
        return render_systemone_prompt(state, q, question_key=question_key).prompt_hash
    except PieDecisionError:
        return pointer_prompt.prompt_hash


def collect_unique_jevbench_pointer_prompts(
    suite: str = "jevbench-240",
    *,
    prompt_version: str = POINTER_PROMPT_VERSION,
) -> list[UniqueJevBenchPointerPrompt]:
    """Enumerate all unique pointer prompts in a JevBench suite, grouped by state prefix."""
    import jevbench as jb

    seen: dict[str, UniqueJevBenchPointerPrompt] = {}

    def _collector(state: Any, questions: dict[str, Any]) -> dict[str, Any]:
        state_json = json.dumps(state, ensure_ascii=False, sort_keys=True)
        state_hash = hashlib.sha256(state_json.encode("utf-8")).hexdigest()[:16]
        answers: dict[str, Any] = {}
        for q_key, q in questions.items():
            pp = render_jevbench_pointer_prompt(
                state, q, question_key=q_key, prompt_version=prompt_version
            )
            if pp.prompt_hash not in seen:
                compat_hash = compute_compat_a1_prompt_hash(
                    state, q, pp, question_key=q_key
                )
                seen[pp.prompt_hash] = UniqueJevBenchPointerPrompt(
                    pointer_prompt_hash=pp.prompt_hash,
                    compat_a1_prompt_hash=compat_hash,
                    state_hash=state_hash,
                    question_type=str(q["type"]),
                    pointer_prompt=pp,
                )
            q_type = q["type"]
            if q_type == "noul":
                answers[q_key] = {"type": "noul", "noul": 0.5}
            elif q_type == "choice":
                opts = list(q["criteria"].keys())
                p = 1.0 / len(opts)
                answers[q_key] = {"type": "choice", "probabilities": {o: p for o in opts}}
            else:
                n_lvl = len(q["criteria"])
                p = 1.0 / n_lvl
                answers[q_key] = {
                    "type": "score",
                    "probabilities": {str(i): p for i in range(n_lvl)},
                }
        return answers

    model = jb.from_callable(_collector, name=f"pointer-collector-{suite}")
    jb.evaluate(model, suite=suite, cache=False, bootstrap=0, progress=False)
    return sorted(
        seen.values(),
        key=lambda x: (
            x.state_hash,
            len(x.pointer_prompt.state_text) + len(x.pointer_prompt.instructions),
            x.pointer_prompt_hash,
        ),
    )


def make_cached_pointer_jevbench_callable(
    score_lookup: Mapping[str, ScoringResult],
    *,
    temperature_cal: float = 1.0,
    prompt_version: str = POINTER_PROMPT_VERSION,
) -> Callable[[Any, dict[str, Any]], dict[str, Any]]:
    """Build a JevBench callable backed by pre-scored pointer results keyed by pointer hash."""

    def _ask(state: Any, questions: dict[str, Any]) -> dict[str, Any]:
        answers: dict[str, Any] = {}
        for q_key, q in questions.items():
            pp = render_jevbench_pointer_prompt(
                state, q, question_key=q_key, prompt_version=prompt_version
            )
            if pp.prompt_hash not in score_lookup:
                raise KeyError(
                    f"Missing pre-scored pointer_prompt_hash={pp.prompt_hash} for {q_key!r}"
                )
            answers[q_key] = scoring_result_to_jevbench_answer(
                q, score_lookup[pp.prompt_hash], temperature_cal=temperature_cal
            )
        return answers

    return _ask


def serialize_jevbench_pointer_scores(
    ups: Sequence[UniqueJevBenchPointerPrompt],
    scored: Sequence[ScoringResult],
    out_path: Path,
) -> None:
    """Write dual-hash `prompt_scores.jsonl.gz` compatible with `scripts/analyze_jevbench.py`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt", encoding="utf-8") as fh:
        for up, sr in zip(ups, scored, strict=True):
            fh.write(
                json.dumps(
                    {
                        "prompt_hash": up.compat_a1_prompt_hash,
                        "pointer_prompt_hash": up.pointer_prompt_hash,
                        "prompt_version": up.pointer_prompt.prompt_version,
                        "state_hash": up.state_hash,
                        "question_type": up.question_type,
                        "canonical_option_ids": list(up.pointer_prompt.canonical_option_ids),
                        "logp_vocab": [float(x) for x in sr.logp_vocab.tolist()],
                        "valid_mass": 1.0,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def score_prompts_with_latency(
    backend: PointerScoringBackend,
    prompts: Sequence[PointerPrompt],
) -> tuple[list[ScoringResult], dict[str, Any]]:
    """Score `PointerPrompt` items in batches while recording p50/p95 batch latency & throughput."""
    if not prompts:
        return [], {
            "num_decisions": 0,
            "num_batches": 0,
            "total_seconds": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "decisions_per_sec": 0.0,
        }

    chunk_sz = max(1, int(backend.batch_size))
    scored: list[ScoringResult] = []
    batch_latencies_ms: list[float] = []
    use_accel_sync = getattr(backend.device, "type", "cpu") != "cpu"

    t_total_start = time.perf_counter()
    for st in range(0, len(prompts), chunk_sz):
        chunk = list(prompts[st : st + chunk_sz])
        if use_accel_sync:
            synchronize_accelerator(backend.device)
        t0 = time.perf_counter()
        batch_res = backend.score_pointer_batch(chunk)
        if use_accel_sync:
            synchronize_accelerator(backend.device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        batch_latencies_ms.append(dt_ms)
        scored.extend(batch_res)
    total_s = max(time.perf_counter() - t_total_start, 1e-9)

    lat_arr = np.asarray(batch_latencies_ms, dtype=np.float64)
    latency = {
        "num_decisions": len(prompts),
        "num_batches": len(batch_latencies_ms),
        "total_seconds": round(total_s, 3),
        "p50_ms": round(float(np.percentile(lat_arr, 50)), 3),
        "p95_ms": round(float(np.percentile(lat_arr, 95)), 3),
        "decisions_per_sec": round(len(prompts) / total_s, 2),
    }
    return scored, latency


def evaluate_pointer_dev(
    backend: PointerScoringBackend,
    *,
    dev_jsonl: Path,
    out_dir: Path,
    tag: str,
    model_ref: str,
    temperature_cal: float = 1.0,
    seed: int = 17,
) -> dict[str, Any]:
    """Evaluate a `PointerScoringBackend` on `v1/dev` JSONL and write `summary.json`."""
    t0 = time.perf_counter()
    prompt_version = str(getattr(backend, "prompt_format", POINTER_PROMPT_VERSION))
    dev_samples, _ = load_samples_and_inline_teachers(dev_jsonl)
    prompts = [
        render_pointer_prompt(
            s.state,
            s.question,
            permutation=0,
            seed=seed,
            sample_id=s.sample_id,
            shuffle_options=True,
            prompt_version=prompt_version,
        )
        for s in dev_samples
    ]
    scored, latency = score_prompts_with_latency(backend, prompts)

    records: list[PredictionRecord] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_dir / "predictions.jsonl.gz", "wt", encoding="utf-8") as fh:
        for s, pp, sr in zip(dev_samples, prompts, scored, strict=True):
            probs = softmax_from_logp(sr.logp_vocab, temperature_cal)
            lvals = (
                [float(lv.value) for lv in s.question.levels]
                if s.question.type == "score"
                else None
            )
            records.append(
                PredictionRecord(
                    sample_id=s.sample_id,
                    group_id=s.group_id,
                    schema_family=s.schema_family,
                    kind=s.question.type,
                    state_lang=s.state_lang,
                    option_ids=list(pp.canonical_option_ids),
                    probs=probs,
                    logp_canonical=sr.logp_vocab,
                    gold_id=str(s.gold_id),
                    level_values=lvals,
                    valid_mass=1.0,
                )
            )
            fh.write(
                json.dumps(
                    {
                        "sample_id": s.sample_id,
                        "group_id": s.group_id,
                        "schema_family": s.schema_family,
                        "is_novel": s.schema_family in DEV_NOVEL_SCHEMA_FAMILIES,
                        "kind": s.question.type,
                        "state_lang": s.state_lang,
                        "option_ids": list(pp.canonical_option_ids),
                        "probs": [float(x) for x in probs.tolist()],
                        "logp_canonical": [float(x) for x in sr.logp_vocab.tolist()],
                        "gold_id": str(s.gold_id),
                        "valid_mass": 1.0,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    ev_all = compute_six_cell_nll(records)
    nov_records = [r for r in records if r.schema_family in DEV_NOVEL_SCHEMA_FAMILIES]
    ev_nov = compute_six_cell_nll(nov_records) if nov_records else None

    summary = {
        "tag": tag,
        "model": model_ref,
        "prompt_version": prompt_version,
        "dev_jsonl": str(dev_jsonl),
        "temperature_cal": temperature_cal,
        "num_total": ev_all.num_total,
        "six_cell_nll": round(ev_all.six_cell_nll, 5),
        "novel_nll": round(ev_nov.six_cell_nll, 5) if ev_nov is not None else None,
        "cell_nlls": {k: round(v, 5) for k, v in ev_all.cell_nlls.items()},
        "choice_accuracy": (
            round(ev_all.choice_accuracy, 5) if ev_all.choice_accuracy is not None else None
        ),
        "choice_accuracy_by_lang": {
            k: round(v, 5) for k, v in ev_all.choice_accuracy_by_lang.items()
        },
        "noul_brier": round(ev_all.noul_brier, 5) if ev_all.noul_brier is not None else None,
        "score_mae": round(ev_all.score_mae, 5) if ev_all.score_mae is not None else None,
        "score_within_one": (
            round(ev_all.score_within_one, 5) if ev_all.score_within_one is not None else None
        ),
        "latency": latency,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[dev] {tag} 6-cell={summary['six_cell_nll']:.4f} "
        f"novel={summary['novel_nll']} "
        f"p50={latency['p50_ms']:.1f}ms p95={latency['p95_ms']:.1f}ms "
        f"({latency['decisions_per_sec']:.1f} dec/s)",
        flush=True,
    )
    return summary


def evaluate_pointer_evalsafe(
    backend: PointerScoringBackend,
    *,
    out_dir: Path,
    tag: str,
    model_ref: str,
    temperature_cal: float = 1.0,
) -> dict[str, Any]:
    """Evaluate a `PointerScoringBackend` on `typesafeAI/evalsafe-customer-service`."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    t0 = time.perf_counter()
    prompt_version = str(getattr(backend, "prompt_format", POINTER_PROMPT_VERSION))
    p_q = hf_hub_download(
        "typesafeAI/evalsafe-customer-service", "data/questions.parquet", repo_type="dataset"
    )
    rows = pq.read_table(p_q).to_pylist()
    rows.sort(
        key=lambda r: (str(r["case_id"]), str(r["state_json"]), str(r["question_instance_id"]))
    )

    prompts = [evalsafe_row_to_pointer_prompt(r, prompt_version=prompt_version) for r in rows]
    scored, latency = score_prompts_with_latency(backend, prompts)
    score_by_id = {str(r["question_instance_id"]): sr for r, sr in zip(rows, scored, strict=True)}
    enriched = [
        {**r, "canonical_option_ids": list(pp.canonical_option_ids)}
        for r, pp in zip(rows, prompts, strict=True)
    ]
    m_cal = compute_evalsafe_metrics(enriched, score_by_id, temperature_cal=temperature_cal)
    m_t1 = compute_evalsafe_metrics(enriched, score_by_id, temperature_cal=1.0)

    out_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_dir / "question_scores.jsonl.gz", "wt", encoding="utf-8") as fh:
        for r, pp, sr in zip(rows, prompts, scored, strict=True):
            fh.write(
                json.dumps(
                    {
                        "question_instance_id": str(r["question_instance_id"]),
                        "case_id": r["case_id"],
                        "node_id": r["node_id"],
                        "question_id": r["question_id"],
                        "kind": r["kind"],
                        "prompt_version": prompt_version,
                        "canonical_option_ids": list(pp.canonical_option_ids),
                        "logp_vocab": [float(x) for x in sr.logp_vocab.tolist()],
                        "valid_mass": 1.0,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    summary = {
        "tag": tag,
        "model": model_ref,
        "prompt_version": prompt_version,
        "temperature_cal": temperature_cal,
        "metrics_calibrated": m_cal,
        "metrics_t1": m_t1,
        "latency": latency,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    cons = m_t1["by_reference"]["consensus"]
    print(
        f"[evalsafe] {tag} T=1.0 consensus={cons['agreement'] * 100:.2f}% "
        f"brier={cons['brier_vs_ref_probs']:.4f} "
        f"p50={latency['p50_ms']:.1f}ms ({latency['decisions_per_sec']:.1f} dec/s)",
        flush=True,
    )
    return summary


def _try_load_jevbench_gold() -> (
    tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]] | None
):
    try:
        from huggingface_hub import hf_hub_download

        p_gold = Path(hf_hub_download("JevBench/jevbench", "gold/gold.jsonl", repo_type="dataset"))
        with p_gold.open("r", encoding="utf-8") as fh:
            gold = {
                r["id"]: r["gold"]
                for r in (json.loads(line) for line in fh if line.strip())
            }
        p_q = Path(hf_hub_download("JevBench/jevbench", "data/questions.jsonl", repo_type="dataset"))
        questions: dict[str, dict[str, Any]] = {}
        with p_q.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                questions.setdefault(r["case_id"], {})[r["question_key"]] = r
        return gold, questions
    except Exception:
        return None


def evaluate_pointer_jevbench(
    backend: PointerScoringBackend,
    *,
    jevbench_suite: str,
    out_dir: Path,
    tag: str,
    model_ref: str,
    temperature_cal: float = 1.0,
    bootstrap: int = 1000,
) -> dict[str, Any]:
    """Evaluate a `PointerScoringBackend` on JevBench and emit dual-hash `prompt_scores.jsonl.gz`."""
    import jevbench as jb

    t0 = time.perf_counter()
    prompt_version = str(getattr(backend, "prompt_format", POINTER_PROMPT_VERSION))
    ups = collect_unique_jevbench_pointer_prompts(jevbench_suite, prompt_version=prompt_version)
    scored, latency = score_prompts_with_latency(backend, [up.pointer_prompt for up in ups])

    out_dir.mkdir(parents=True, exist_ok=True)
    serialize_jevbench_pointer_scores(ups, scored, out_dir / "prompt_scores.jsonl.gz")

    lookup = {up.pointer_prompt_hash: sr for up, sr in zip(ups, scored, strict=True)}
    fn = make_cached_pointer_jevbench_callable(
        lookup, temperature_cal=temperature_cal, prompt_version=prompt_version
    )
    suites = (
        ["jevbench-mini", "jevbench-240"]
        if jevbench_suite == "jevbench-240"
        else [jevbench_suite]
    )

    gold_refs = _try_load_jevbench_gold() if jevbench_suite != "examples" else None
    suite_res: dict[str, Any] = {}
    for s_name in suites:
        rep = jb.evaluate(
            jb.from_callable(fn, name=f"piedecision-{tag}"),
            suite=s_name,
            cache=False,
            bootstrap=bootstrap,
            progress=False,
        )
        rep.save(out_dir / f"{s_name}.json.gz")
        entry: dict[str, Any] = {
            "overall": rep.overall,
            "dimensions": dict(rep.dimensions),
        }
        if gold_refs is not None:
            gold, questions = gold_refs
            with contextlib.suppress(Exception):
                entry["gold"] = compute_jevbench_gold_metrics(
                    {"scores": rep.scores, "result": rep.result}, gold, questions
                )
        suite_res[s_name] = entry
        print(
            f"[jevbench] {tag} {s_name}: overall={rep.overall * 100:.2f} "
            f"dims={rep.dimensions}",
            flush=True,
        )

    summary = {
        "tag": tag,
        "model": model_ref,
        "prompt_version": prompt_version,
        "temperature_cal": temperature_cal,
        "unique_prompts": len(ups),
        "latency": latency,
        "suites": suite_res,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _resolve_torch_dtype(
    dtype_flag: str,
    device_prefer: AcceleratorPreference = "auto",
) -> Any:
    return detect_accelerator(device_prefer, dtype_override=dtype_flag).dtype


def fit_pointer_temperature(
    backend: PointerScoringBackend,
    *,
    cal_fit_jsonl: Path,
    seed: int = 17,
    t_min: float = 0.5,
    t_max: float = 2.5,
) -> dict[str, Any]:
    """Fit a single type-agnostic global scalar temperature T_cal on `cal_fit_jsonl`."""
    prompt_version = str(getattr(backend, "prompt_format", POINTER_PROMPT_VERSION))
    raw_samples, _ = load_samples_and_inline_teachers(cal_fit_jsonl)
    cal_samples = [s for s in raw_samples if s.gold_id is not None]
    prompts = [
        render_pointer_prompt(
            s.state,
            s.question,
            permutation=0,
            seed=seed,
            sample_id=s.sample_id,
            shuffle_options=True,
            prompt_version=prompt_version,
        )
        for s in cal_samples
    ]
    scored, latency = score_prompts_with_latency(backend, prompts)
    logp_list = [sr.logp_vocab for sr in scored]
    gold_indices = [
        pp.canonical_option_ids.index(str(s.gold_id))
        for s, pp in zip(cal_samples, prompts, strict=True)
    ]
    cal = fit_temperature(logp_list, gold_indices, t_min=t_min, t_max=t_max)
    return {
        "temperature": round(float(cal.temperature), 6),
        "nll_before": round(float(cal.nll_before), 6),
        "nll_after": round(float(cal.nll_after), 6),
        "num_samples": int(cal.num_samples),
        "cal_fit_jsonl": str(cal_fit_jsonl),
        "latency": latency,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for `eval_pointer_v2.py`."""
    p = argparse.ArgumentParser(
        description="Portable v1/dev, JevBench, and EvalSafe evaluator for PieDecision v2-Pointer"
    )
    p.add_argument(
        "--model",
        "--model-dir",
        dest="model",
        required=True,
        help="Saved PieDecisionPointerModel checkpoint directory",
    )
    p.add_argument("--tag", default="pointer_v2_eval", help="Output tag under data/runs/*/<tag>")
    p.add_argument(
        "--benchmark",
        choices=["dev", "jevbench", "evalsafe", "both", "all"],
        default="all",
        help="Benchmark suite(s) to run (default: all)",
    )
    p.add_argument(
        "--dev-jsonl",
        default="",
        help=f"Path to v1/dev JSONL (auto-uses {DEFAULT_DEV_JSONL} if present when --benchmark all)",
    )
    p.add_argument(
        "--jevbench-suite",
        choices=["examples", "jevbench-mini", "jevbench-240"],
        default="jevbench-240",
    )
    p.add_argument("--temperature-cal", type=float, default=1.0)
    p.add_argument(
        "--cal-fit-jsonl",
        default="",
        help=f"Optional cal_fit JSONL path (default when --auto-calibrate: {DEFAULT_CAL_FIT_JSONL})",
    )
    p.add_argument(
        "--auto-calibrate",
        action="store_true",
        help="Fit a single type-agnostic scalar T_cal on --cal-fit-jsonl and apply across all suites",
    )
    p.add_argument(
        "--max-prompt-tokens",
        type=int,
        default=DEFAULT_POINTER_MAX_PROMPT_TOKENS,
        help=f"Maximum prompt token budget (default: {DEFAULT_POINTER_MAX_PROMPT_TOKENS})",
    )
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument(
        "--max-batch-tokens",
        type=int,
        default=DEFAULT_POINTER_MAX_PROMPT_TOKENS,
        help=f"Max padded tokens per eval batch (default: {DEFAULT_POINTER_MAX_PROMPT_TOKENS})",
    )
    p.add_argument("--compile", action="store_true", help="Enable torch.compile on the pointer model")
    p.add_argument(
        "--device",
        choices=["auto", "tpu", "cuda", "cpu"],
        default="auto",
        help="Target accelerator ('auto' prefers torch_tpu -> torch_xla -> cuda -> cpu)",
    )
    p.add_argument(
        "--tpu-static-shapes",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Pad eval batches to static TPU/XLA (B, T, K) buckets (default: auto-enabled on TPU)",
    )
    p.add_argument(
        "--tpu-seq-buckets",
        default=",".join(str(x) for x in DEFAULT_TPU_SEQ_BUCKETS),
        help="Comma-separated static sequence buckets (multiples of 64) for TPU eval",
    )
    p.add_argument(
        "--tpu-k-buckets",
        default=",".join(str(x) for x in DEFAULT_TPU_K_BUCKETS),
        help="Comma-separated static K buckets for TPU eval",
    )
    p.add_argument(
        "--dtype",
        choices=["auto", "bfloat16", "float16", "float32"],
        default="auto",
    )
    p.add_argument("--device-map", default="", help="Optional HF device_map (e.g. 'auto')")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--out-root", default="data/runs")
    return p.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    dtype = _resolve_torch_dtype(args.dtype, args.device)
    backend = PointerScoringBackend.from_pretrained(
        args.model,
        max_prompt_tokens=args.max_prompt_tokens,
        batch_size=args.batch_size,
        max_batch_tokens=args.max_batch_tokens,
        truncate_state=True,
        compile_model=args.compile,
        dtype=dtype,
        device_map=args.device_map or None,
        device_prefer=args.device,
        static_shape_buckets=args.tpu_static_shapes,
        seq_buckets=parse_int_buckets(args.tpu_seq_buckets),
        k_buckets=parse_int_buckets(args.tpu_k_buckets),
    )
    orig_model = getattr(backend.model, "_orig_mod", backend.model)
    backbone_param = next(orig_model.backbone.parameters(), None)
    backbone_dtype = backbone_param.dtype if backbone_param is not None else None
    print(
        f"[eval_pointer_v2] Loaded pointer model={args.model} "
        f"device={backend.device} runtime={backend.runtime_kind} "
        f"static_buckets={backend.static_shape_buckets} backbone_dtype={backbone_dtype}",
        flush=True,
    )
    out_root = Path(args.out_root)
    temperature_cal = float(args.temperature_cal)
    if args.auto_calibrate:
        cal_path = Path(args.cal_fit_jsonl) if args.cal_fit_jsonl else DEFAULT_CAL_FIT_JSONL
        if cal_path.is_file():
            cal_info = fit_pointer_temperature(
                backend,
                cal_fit_jsonl=cal_path,
                seed=args.seed,
            )
            temperature_cal = float(cal_info["temperature"])
            cal_out = out_root / "calibration" / args.tag
            cal_out.mkdir(parents=True, exist_ok=True)
            (cal_out / "calibration_fit.json").write_text(
                json.dumps(cal_info, indent=2), encoding="utf-8"
            )
            print(
                f"[cal_fit] {args.tag}: fitted global T_cal={temperature_cal:.4f} "
                f"(N={cal_info['num_samples']}, nll {cal_info['nll_before']:.4f} -> {cal_info['nll_after']:.4f})",
                flush=True,
            )
        else:
            print(f"[cal_fit] Skipping auto-calibration (file not found: {cal_path})", flush=True)

    run_dev = args.benchmark in ("dev", "all")
    run_evalsafe = args.benchmark in ("evalsafe", "both", "all")
    run_jevbench = args.benchmark in ("jevbench", "both", "all")

    if run_dev:
        dev_path = Path(args.dev_jsonl) if args.dev_jsonl else DEFAULT_DEV_JSONL
        if dev_path.is_file():
            evaluate_pointer_dev(
                backend,
                dev_jsonl=dev_path,
                out_dir=out_root / "dev" / args.tag,
                tag=args.tag,
                model_ref=args.model,
                temperature_cal=temperature_cal,
                seed=args.seed,
            )
        elif args.benchmark == "dev":
            raise FileNotFoundError(f"v1/dev JSONL not found: {dev_path}")
        else:
            print(f"[dev] Skipping v1/dev (file not found: {dev_path})", flush=True)

    if run_evalsafe:
        evaluate_pointer_evalsafe(
            backend,
            out_dir=out_root / "evalsafe" / args.tag,
            tag=args.tag,
            model_ref=args.model,
            temperature_cal=temperature_cal,
        )

    if run_jevbench:
        evaluate_pointer_jevbench(
            backend,
            jevbench_suite=args.jevbench_suite,
            out_dir=out_root / "jevbench" / args.tag,
            tag=args.tag,
            model_ref=args.model,
            temperature_cal=temperature_cal,
            bootstrap=args.bootstrap,
        )


if __name__ == "__main__":
    main()
