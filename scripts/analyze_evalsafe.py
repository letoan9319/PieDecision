"""Compare PieDecision EvalSafe predictions against all 9 published models in typesafeAI/evalsafe-customer-service."""

from __future__ import annotations

import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from piedecision.evalsafe_eval import (
    compute_evalsafe_metrics,
    evalsafe_row_to_rendered_prompt,
    extract_reference_probs,
)
from piedecision.scoring import total_variation_distance
from piedecision.serve import ScoringResult

REPO_ROOT = Path(__file__).resolve().parent.parent
EVALSAFE_DIR = REPO_ROOT / "data" / "runs" / "evalsafe"
DATASET_REPO = "typesafeAI/evalsafe-customer-service"


def load_question_scores(path: Path) -> dict[str, ScoringResult]:
    out: dict[str, ScoringResult] = {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            out[str(r["question_instance_id"])] = ScoringResult(
                logp_vocab=np.asarray(r["logp_vocab"], dtype=np.float32),
                valid_mass=float(r["valid_mass"]),
            )
    return out


def _canon_state(raw: str) -> str:
    return json.dumps(json.loads(raw), sort_keys=True, ensure_ascii=False)


def score_published_baselines(
    questions_rows: list[dict[str, Any]],
    run_results_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute exact per-question consensus/openai/anthropic metrics + cost/latency for all 9 HF models."""
    # Map (case_id, node_id, question_id, canonical_state_json) -> question row
    q_by_key: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for r in questions_rows:
        key = (
            str(r["case_id"]),
            str(r["node_id"]),
            str(r["question_id"]),
            _canon_state(str(r["state_json"])),
        )
        q_by_key[key] = r

    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rr in run_results_rows:
        m_obj = rr["model"]
        m_name = f"{m_obj['provider']}/{m_obj['name']}" if isinstance(m_obj, dict) else str(m_obj)
        by_model[m_name].append(rr)

    results: dict[str, Any] = {}
    for m_name, m_runs in sorted(by_model.items()):
        total_cost = sum(float(r.get("cost_usd") or 0.0) for r in m_runs)
        total_wall = sum(float(r.get("wall_time_s") or 0.0) for r in m_runs)
        total_qs_answered = 0

        ref_stats: dict[str, dict[str, Any]] = {}
        for ref_name in ("consensus", "openai", "anthropic"):
            agrees: list[float] = []
            briers_soft: list[float] = []
            tvs: list[float] = []
            lls: list[float] = []
            by_kind: dict[str, dict[str, list[float]]] = defaultdict(
                lambda: {"agree": [], "brier_soft": [], "tv": [], "ll": []}
            )

            for rr in m_runs:
                cid = str(rr["case_id"])
                for q_ans in rr.get("questions") or []:
                    key = (
                        cid,
                        str(q_ans["node_id"]),
                        str(q_ans["question_id"]),
                        _canon_state(str(q_ans["state_json"])),
                    )
                    q_ref = q_by_key.get(key)
                    if q_ref is None:
                        continue
                    opt_ids = q_ref["canonical_option_ids"]
                    kind = str(q_ref["kind"])
                    p_ref = extract_reference_probs(q_ref.get(ref_name), opt_ids)
                    p_mod = extract_reference_probs(q_ans, opt_ids)
                    if p_ref is None or p_mod is None:
                        continue
                    if ref_name == "consensus":
                        total_qs_answered += 1

                    ref_idx = int(np.argmax(p_ref))
                    mod_top = float(np.max(p_mod))
                    winners = [i for i, v in enumerate(p_mod) if abs(float(v) - mod_top) <= 1e-9]
                    agree = (1.0 / len(winners)) if ref_idx in winners else 0.0
                    bs = float(np.sum((p_mod - p_ref) ** 2))
                    tv = total_variation_distance(p_mod, p_ref)
                    ll = -math.log(max(float(p_mod[ref_idx]), 1e-12))

                    agrees.append(agree)
                    briers_soft.append(bs)
                    tvs.append(tv)
                    lls.append(ll)
                    by_kind[kind]["agree"].append(agree)
                    by_kind[kind]["brier_soft"].append(bs)
                    by_kind[kind]["tv"].append(tv)
                    by_kind[kind]["ll"].append(ll)

            n = len(agrees)
            ref_stats[ref_name] = {
                "n": n,
                "agreement": (sum(agrees) / n) if n else None,
                "brier_vs_ref_probs": (sum(briers_soft) / n) if n else None,
                "tv_vs_ref": (sum(tvs) / n) if n else None,
                "log_loss": (sum(lls) / n) if n else None,
                "by_kind": {
                    k: {
                        "n": len(b["agree"]),
                        "agreement": sum(b["agree"]) / len(b["agree"]),
                        "brier_vs_ref_probs": sum(b["brier_soft"]) / len(b["brier_soft"]),
                        "tv_vs_ref": sum(b["tv"]) / len(b["tv"]),
                    }
                    for k, b in sorted(by_kind.items())
                },
            }

        results[m_name] = {
            "cases": len(m_runs),
            "questions_scored_consensus": total_qs_answered,
            "total_cost_usd": round(total_cost, 4),
            "usd_per_1k_questions": round(1000.0 * total_cost / max(total_qs_answered, 1), 4),
            "mean_wall_time_per_case_s": round(total_wall / max(len(m_runs), 1), 3),
            "by_reference": ref_stats,
        }
    return results


def main() -> None:
    p_q = hf_hub_download(DATASET_REPO, "data/questions.parquet", repo_type="dataset")
    p_rr = hf_hub_download(DATASET_REPO, "data/run_results.parquet", repo_type="dataset")
    q_rows = pq.read_table(p_q).to_pylist()
    for r in q_rows:
        r["canonical_option_ids"] = evalsafe_row_to_rendered_prompt(r).canonical_option_ids
    rr_rows = pq.read_table(p_rr).to_pylist()

    published = score_published_baselines(q_rows, rr_rows)
    piedecision_runs: dict[str, Any] = {}

    if EVALSAFE_DIR.is_dir():
        for run_dir in sorted(EVALSAFE_DIR.iterdir()):
            scores_file = run_dir / "question_scores.jsonl.gz"
            summary_file = run_dir / "summary.json"
            if not scores_file.is_file():
                continue
            scores = load_question_scores(scores_file)
            summary = json.loads(summary_file.read_text(encoding="utf-8")) if summary_file.is_file() else {}
            t_by_type = summary.get("temperature_by_type")
            t_cal = float(summary.get("temperature_cal", 1.0))
            piedecision_runs[run_dir.name] = {
                "summary_meta": {
                    "temperature_cal": t_cal,
                    "temperature_by_type": t_by_type,
                    "timings_seconds": summary.get("timings_seconds"),
                    "cost": summary.get("cost"),
                    "valid_mass_stats": summary.get("valid_mass_stats"),
                },
                "calibrated": compute_evalsafe_metrics(
                    q_rows, scores, temperature_cal=t_cal, temperature_by_type=t_by_type
                ),
                "raw_t1": compute_evalsafe_metrics(q_rows, scores, temperature_cal=1.0),
            }

    out = {
        "dataset": DATASET_REPO,
        "total_questions": len(q_rows),
        "published_models": published,
        "piedecision_models": piedecision_runs,
    }
    out_path = EVALSAFE_DIR / "evalsafe_comparison.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path}\n")

    print("=== EVALSAFE CUSTOMER SERVICE COMPARISON (Consensus Reference, N=3,287) ===")
    print(f"{'Model':48s} | {'Agree':>6s} | {'Noul':>6s} | {'Choice':>6s} | {'Score':>6s} | {'Brier':>6s} | {'TV':>6s} | {'$/1k q':>7s}")
    print("-" * 108)
    for m_name, d in published.items():
        c = d["by_reference"]["consensus"]
        bk = c["by_kind"]
        print(
            f"{m_name:48s} | {c['agreement']*100:5.2f}% | "
            f"{bk['noul']['agreement']*100:5.2f}% | {bk['choice']['agreement']*100:5.2f}% | "
            f"{bk['score']['agreement']*100:5.2f}% | {c['brier_vs_ref_probs']:.4f} | "
            f"{c['tv_vs_ref']:.4f} | ${d['usd_per_1k_questions']:6.4f}"
        )
    for tag, d in piedecision_runs.items():
        cost_1k = (d["summary_meta"].get("cost") or {}).get("usd_per_1k_valid", 0.0)
        for variant in ("calibrated", "raw_t1"):
            c = d[variant]["by_reference"]["consensus"]
            bk = c["by_kind"]
            label = f"PieDecision/{tag} ({variant})"
            print(
                f"{label:48s} | {c['agreement']*100:5.2f}% | "
                f"{bk['noul']['agreement']*100:5.2f}% | {bk['choice']['agreement']*100:5.2f}% | "
                f"{bk['score']['agreement']*100:5.2f}% | {c['brier_vs_ref_probs']:.4f} | "
                f"{c['tv_vs_ref']:.4f} | ${cost_1k:6.4f}"
            )


if __name__ == "__main__":
    main()
