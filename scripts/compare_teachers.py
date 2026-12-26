"""Evaluate and compare teacher soft-label quality (e.g. Qwen4-35B-A3B BF16 vs Qwen3.8-27B).

Reads teacher predictions from either:
- Parquet shard directory (`shard_*.parquet`, auto-averaging multi-permutation passes), OR
- Pre-joined JSONL containing an inline `teacher.teacher_logp_vocab` field (e.g. `dev_1200_with_qwen38.jsonl`).

Outputs overall & per-type (`choice`, `noul`, `score`) Accuracy, Brier, NLL/Log-Loss,
Valid Mass, plus head-to-head Top-1 Agreement and Total Variation Distance (TV).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from piedecision.data import load_dataset_jsonl, read_teacher_shard
from piedecision.schema import DecisionSample
from piedecision.scoring import (
    aggregate_permutation_passes,
    softmax_from_logp,
    total_variation_distance,
    valid_mass_from_logp,
)


def load_teacher_probs_from_parquet(parquet_dir: Path) -> dict[str, tuple[np.ndarray, float]]:
    """Load Parquet shards and average multi-permutation passes per sample_id."""
    passes: dict[str, list[np.ndarray]] = defaultdict(list)
    vms: dict[str, list[float]] = defaultdict(list)
    for pq_path in sorted(parquet_dir.glob("shard_*.parquet")):
        for row in read_teacher_shard(pq_path):
            lp = np.asarray(row.logp_vocab, dtype=np.float64)
            passes[row.sample_id].append(lp)
            vms[row.sample_id].append(float(row.valid_mass))

    out: dict[str, tuple[np.ndarray, float]] = {}
    for sid, lp_list in passes.items():
        probs = (
            softmax_from_logp(lp_list[0], temperature=1.0)
            if len(lp_list) == 1
            else aggregate_permutation_passes(lp_list, temperature=1.0)
        )
        out[sid] = (probs, float(np.mean(vms[sid])))
    return out


def load_teacher_probs_from_inline_jsonl(path: Path) -> dict[str, tuple[np.ndarray, float]]:
    """Load inline `teacher.teacher_logp_vocab` predictions from a Colab pre-joined JSONL."""
    out: dict[str, tuple[np.ndarray, float]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            raw = json.loads(line)
            sid = str(raw["sample_id"])
            teacher = raw.get("teacher")
            if not isinstance(teacher, dict) or "teacher_logp_vocab" not in teacher:
                continue
            lp = np.asarray(teacher["teacher_logp_vocab"], dtype=np.float64)
            probs = softmax_from_logp(lp, temperature=1.0)
            vm = float(teacher.get("valid_mass", valid_mass_from_logp(lp)))
            out[sid] = (probs, vm)
    return out


def _summarize_bucket(rows: list[dict[str, float]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0, "accuracy": 0.0, "brier": 0.0, "nll": 0.0, "mean_valid_mass": 0.0, "min_valid_mass": 0.0}
    return {
        "count": len(rows),
        "accuracy": float(np.mean([r["correct"] for r in rows])),
        "brier": float(np.mean([r["brier"] for r in rows])),
        "nll": float(np.mean([r["nll"] for r in rows])),
        "mean_valid_mass": float(np.mean([r["vm"] for r in rows])),
        "min_valid_mass": float(np.min([r["vm"] for r in rows])),
    }


def evaluate_teacher_predictions(
    samples: list[DecisionSample],
    *,
    parquet_dir: Path | None = None,
    inline_jsonl: Path | None = None,
    name: str = "teacher",
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Evaluate teacher soft labels against gold-labeled DecisionSamples."""
    if parquet_dir is not None:
        pred_map = load_teacher_probs_from_parquet(parquet_dir)
    elif inline_jsonl is not None:
        pred_map = load_teacher_probs_from_inline_jsonl(inline_jsonl)
    else:
        raise ValueError("Specify either parquet_dir or inline_jsonl")

    all_rows: list[dict[str, float]] = []
    by_kind: dict[str, list[dict[str, float]]] = defaultdict(list)
    probs_by_id: dict[str, list[float]] = {}
    gold_total = 0

    for s in samples:
        if s.gold_id is None:
            continue
        gold_total += 1
        if s.sample_id not in pred_map:
            continue
        probs, vm = pred_map[s.sample_id]
        canon = s.question.canonical_option_ids()
        if s.gold_id not in canon or len(probs) != len(canon):
            continue
        g_idx = canon.index(s.gold_id)
        pred_idx = int(np.argmax(probs))
        y = np.zeros(len(canon), dtype=np.float64)
        y[g_idx] = 1.0
        brier = float(np.sum((probs - y) ** 2))
        nll = float(-math.log(max(float(probs[g_idx]), eps)))
        rec = {
            "correct": 1.0 if pred_idx == g_idx else 0.0,
            "brier": brier,
            "nll": nll,
            "vm": float(vm),
        }
        all_rows.append(rec)
        by_kind[s.question.type].append(rec)
        probs_by_id[s.sample_id] = [float(x) for x in probs.tolist()]

    return {
        "name": name,
        "gold_total": gold_total,
        "coverage": (len(all_rows) / gold_total) if gold_total else 0.0,
        "overall": _summarize_bucket(all_rows),
        "by_kind": {k: _summarize_bucket(v) for k, v in sorted(by_kind.items())},
        "_probs_by_id": probs_by_id,
    }


def compare_teacher_reports(report_a: dict[str, Any], report_b: dict[str, Any]) -> dict[str, Any]:
    """Compare Teacher A (challenger/new) against Teacher B (baseline/old) on overlapping samples."""
    pa = report_a.get("_probs_by_id", {})
    pb = report_b.get("_probs_by_id", {})
    shared = sorted(set(pa) & set(pb))

    tvs: list[float] = []
    agree = 0
    for sid in shared:
        va = np.asarray(pa[sid], dtype=np.float64)
        vb = np.asarray(pb[sid], dtype=np.float64)
        if len(va) != len(vb):
            continue
        tvs.append(total_variation_distance(va, vb))
        if int(np.argmax(va)) == int(np.argmax(vb)):
            agree += 1

    ov_a = report_a["overall"]
    ov_b = report_b["overall"]
    return {
        "teacher_a": report_a["name"],
        "teacher_b": report_b["name"],
        "overlap_count": len(tvs),
        "delta_accuracy": float(ov_a["accuracy"] - ov_b["accuracy"]),
        "delta_brier": float(ov_a["brier"] - ov_b["brier"]),
        "delta_nll": float(ov_a["nll"] - ov_b["nll"]),
        "top1_agreement": (agree / len(tvs)) if tvs else 0.0,
        "mean_tv": float(np.mean(tvs)) if tvs else 0.0,
        "median_tv": float(np.median(tvs)) if tvs else 0.0,
        "p95_tv": float(np.percentile(tvs, 95)) if tvs else 0.0,
    }


def _strip_private(rep: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in rep.items() if not k.startswith("_")}


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate & compare teacher soft-label Parquet/JSONL runs.")
    p.add_argument("--dataset-jsonl", required=True, help="Gold dataset JSONL (e.g. dev.jsonl or dev_ext_v13.jsonl)")
    p.add_argument("--teacher-a-parquet", required=True, help="Teacher A Parquet dir (e.g. Qwen4-35B-A3B BF16)")
    p.add_argument("--teacher-a-name", default="Qwen4-35B-A3B-BF16")
    p.add_argument("--teacher-b-parquet", default="", help="Optional Teacher B Parquet dir")
    p.add_argument("--teacher-b-inline-jsonl", default="", help="Optional Teacher B inline JSONL (e.g. dev_1200_with_qwen38.jsonl)")
    p.add_argument("--teacher-b-name", default="Qwen3.8-27B")
    p.add_argument("--output-json", default="", help="Optional output JSON report path")
    args = p.parse_args()

    samples = load_dataset_jsonl(Path(args.dataset_jsonl))
    rep_a = evaluate_teacher_predictions(
        samples, parquet_dir=Path(args.teacher_a_parquet), name=args.teacher_a_name
    )

    payload: dict[str, Any] = {
        "dataset": str(args.dataset_jsonl),
        "teacher_a": _strip_private(rep_a),
    }
    print(f"\n=== {rep_a['name']} on {Path(args.dataset_jsonl).name} ===")
    print(json.dumps(payload["teacher_a"], indent=2))

    if args.teacher_b_parquet or args.teacher_b_inline_jsonl:
        rep_b = evaluate_teacher_predictions(
            samples,
            parquet_dir=Path(args.teacher_b_parquet) if args.teacher_b_parquet else None,
            inline_jsonl=Path(args.teacher_b_inline_jsonl) if args.teacher_b_inline_jsonl else None,
            name=args.teacher_b_name,
        )
        cmp = compare_teacher_reports(rep_a, rep_b)
        payload["teacher_b"] = _strip_private(rep_b)
        payload["comparison"] = cmp
        print(f"\n=== Head-to-Head: {rep_a['name']} vs {rep_b['name']} ===")
        print(json.dumps(cmp, indent=2))

    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[compare_teachers] saved report -> {out_p}")


if __name__ == "__main__":
    main()
