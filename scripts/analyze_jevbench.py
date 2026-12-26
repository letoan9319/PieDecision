"""Offline JevBench analysis: evaluate Auto Cascade, T=1 ablations, gold metrics, and leaderboard comparison."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import jevbench as jb
import numpy as np
from huggingface_hub import hf_hub_download

from piedecision.jevbench_eval import (
    compute_jevbench_gold_metrics,
    make_cached_jevbench_callable,
    make_cascade_jevbench_callable,
)
from piedecision.serve import CascadePolicy, ScoringResult

REPO_ROOT = Path(__file__).resolve().parent.parent
JEVBENCH_DIR = REPO_ROOT / "data" / "runs" / "jevbench"
RELEASE_CFG_PATH = REPO_ROOT / "configs" / "release.json"


def load_prompt_scores(path: Path) -> dict[str, ScoringResult]:
    lookup: dict[str, ScoringResult] = {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            lookup[r["prompt_hash"]] = ScoringResult(
                logp_vocab=np.asarray(r["logp_vocab"], dtype=np.float32),
                valid_mass=float(r["valid_mass"]),
            )
    return lookup


def load_hf_jevbench_references() -> tuple[
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    p_lb = Path(hf_hub_download("JevBench/jevbench", "data/leaderboard.jsonl", repo_type="dataset"))
    with p_lb.open("r", encoding="utf-8") as fh:
        leaderboard = [json.loads(line) for line in fh if line.strip()]

    p_gold = Path(hf_hub_download("JevBench/jevbench", "gold/gold.jsonl", repo_type="dataset"))
    with p_gold.open("r", encoding="utf-8") as fh:
        gold = {r["id"]: r["gold"] for r in (json.loads(line) for line in fh if line.strip())}

    p_q = Path(hf_hub_download("JevBench/jevbench", "data/questions.jsonl", repo_type="dataset"))
    questions: dict[str, dict[str, Any]] = {}
    with p_q.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            questions.setdefault(r["case_id"], {})[r["question_key"]] = r
    return leaderboard, gold, questions


def summarize_report(
    report: jb.Report,
    gold: dict[str, dict[str, Any]],
    questions: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    raw_dict = {
        "scores": report.scores,
        "result": report.result,
    }
    gold_metrics = compute_jevbench_gold_metrics(raw_dict, gold, questions)
    rels = {k: float(v) for k, v in report.relations.items() if v is not None}
    sorted_rels = sorted(rels.items(), key=lambda kv: kv[1])
    return {
        "overall": round(float(report.overall), 6),
        "ci_overall": [round(float(x), 6) for x in report.scores["ci"]["overall"]],
        "dimensions": {k: round(float(v), 6) for k, v in report.dimensions.items()},
        "groups": {
            k: round(float(v), 6) if v is not None else None
            for k, v in report.groups.items()
        },
        "gold": gold_metrics,
        "weakest_relations": [{"relation": k, "score": round(v, 4)} for k, v in sorted_rels[:8]],
        "strongest_relations": [
            {"relation": k, "score": round(v, 4)} for k, v in sorted_rels[-8:][::-1]
        ],
    }


def evaluate_from_lookup(
    name: str,
    fn: Any,
    out_dir: Path,
    gold: dict[str, dict[str, Any]],
    questions: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    res: dict[str, Any] = {}
    for suite in ("jevbench-mini", "jevbench-240"):
        model = jb.from_callable(fn, name=name)
        report = jb.evaluate(model, suite=suite, cache=False, bootstrap=1000, progress=False)
        report.save(out_dir / f"{suite}.json.gz")
        res[suite] = summarize_report(report, gold, questions)
    return res


def main() -> None:
    release_cfg = json.loads(RELEASE_CFG_PATH.read_text(encoding="utf-8"))
    leaderboard, gold, questions = load_hf_jevbench_references()

    std_scores_path = JEVBENCH_DIR / "standard_4b_v1" / "prompt_scores.jsonl.gz"
    tiny_scores_path = JEVBENCH_DIR / "tiny_0_8b_v1_1" / "prompt_scores.jsonl.gz"
    zeroshot_scores_path = JEVBENCH_DIR / "zeroshot_4b" / "prompt_scores.jsonl.gz"

    if not std_scores_path.is_file() or not tiny_scores_path.is_file():
        raise FileNotFoundError(
            f"Missing prompt_scores.jsonl.gz under {JEVBENCH_DIR}. Download Modal runs first."
        )

    std_lookup = load_prompt_scores(std_scores_path)
    tiny_lookup = load_prompt_scores(tiny_scores_path)
    print(f"Loaded lookups: standard={len(std_lookup)}, tiny={len(tiny_lookup)}")

    std_tier = release_cfg["tiers"]["standard"]
    t_std = float(
        (std_tier.get("previous_v1_1_reference") or {}).get(
            "temperature_cal", std_tier["temperature_cal"]
        )
    )
    t_tiny = float(release_cfg["tiers"]["tiny"]["temperature_cal"])
    c_cfg = release_cfg["cascade"]
    policy = CascadePolicy(
        choice_threshold=c_cfg["choice_threshold"],
        noul_t_low=c_cfg["noul_t_low"],
        noul_t_high=c_cfg["noul_t_high"],
        score_threshold=c_cfg["score_threshold"],
        min_valid_mass=c_cfg["min_valid_mass"],
    )

    models_out: dict[str, Any] = {}

    # 1. PieDecision Standard (4B) — Calibrated (release) + Uncalibrated T=1.0 ablation
    print("Scoring PieDecision Standard (4B) [T_cal]...")
    models_out["piedecision_standard_4b_cal"] = evaluate_from_lookup(
        "piedecision-standard-4b-v1",
        make_cached_jevbench_callable(std_lookup, temperature_cal=t_std),
        JEVBENCH_DIR / "standard_4b_v1_cal",
        gold,
        questions,
    )
    print("Scoring PieDecision Standard (4B) [T=1.0]...")
    models_out["piedecision_standard_4b_t1"] = evaluate_from_lookup(
        "piedecision-standard-4b-v1-t1",
        make_cached_jevbench_callable(std_lookup, temperature_cal=1.0),
        JEVBENCH_DIR / "standard_4b_v1_t1",
        gold,
        questions,
    )

    # 2. PieDecision Tiny (0.8B) — Calibrated (release) + Uncalibrated T=1.0 ablation
    print("Scoring PieDecision Tiny (0.8B) [T_cal]...")
    models_out["piedecision_tiny_0_8b_cal"] = evaluate_from_lookup(
        "piedecision-tiny-0_8b-v1_1",
        make_cached_jevbench_callable(tiny_lookup, temperature_cal=t_tiny),
        JEVBENCH_DIR / "tiny_0_8b_v1_1_cal",
        gold,
        questions,
    )
    print("Scoring PieDecision Tiny (0.8B) [T=1.0]...")
    models_out["piedecision_tiny_0_8b_t1"] = evaluate_from_lookup(
        "piedecision-tiny-0_8b-v1_1-t1",
        make_cached_jevbench_callable(tiny_lookup, temperature_cal=1.0),
        JEVBENCH_DIR / "tiny_0_8b_v1_1_t1",
        gold,
        questions,
    )

    # 3. PieDecision Auto Cascade (Tiny -> Standard) using frozen configs/release.json policy
    print("Scoring PieDecision Auto Cascade (Tiny -> Standard)...")
    cascade_res: dict[str, Any] = {}
    cascade_routing: dict[str, Any] = {}
    for suite in ("jevbench-mini", "jevbench-240"):
        c_fn, c_stats = make_cascade_jevbench_callable(
            tiny_lookup,
            std_lookup,
            policy=policy,
            tiny_temperature_cal=t_tiny,
            standard_temperature_cal=t_std,
        )
        m = jb.from_callable(c_fn, name="piedecision-auto-cascade-v1_1")
        rep = jb.evaluate(m, suite=suite, cache=False, bootstrap=1000, progress=False)
        rep.save(JEVBENCH_DIR / "auto_cascade_v1_1" / f"{suite}.json.gz")
        cascade_res[suite] = summarize_report(rep, gold, questions)
        uniq_tiers = c_stats.pop("unique_prompt_tier")
        n_uniq = len(uniq_tiers)
        n_uniq_tiny = sum(1 for v in uniq_tiers.values() if v == "tiny")
        c_stats["tiny_coverage_all_calls"] = round(
            c_stats["tiny_accepted"] / max(c_stats["total_questions"], 1), 4
        )
        c_stats["unique_prompts"] = n_uniq
        c_stats["unique_tiny_coverage"] = round(n_uniq_tiny / max(n_uniq, 1), 4)
        cascade_routing[suite] = c_stats
    models_out["piedecision_auto_cascade"] = {**cascade_res, "routing": cascade_routing}

    # 4. Optional Standard 4B v1.2 (B2) run if downloaded
    std12_scores_path = JEVBENCH_DIR / "standard_4b_v1_2" / "prompt_scores.jsonl.gz"
    if std12_scores_path.is_file():
        print("Scoring PieDecision Standard (4B) v1.2 [per-type T_cal & T=1.0]...")
        std12_lookup = load_prompt_scores(std12_scores_path)
        sp12 = JEVBENCH_DIR / "standard_4b_v1_2" / "summary.json"
        meta12 = json.loads(sp12.read_text(encoding="utf-8")) if sp12.is_file() else {}
        t_by_type_12 = meta12.get("temperature_by_type")
        t_cal_12 = float(meta12.get("temperature_cal", 1.0))
        models_out["piedecision_standard_4b_v1_2_cal"] = evaluate_from_lookup(
            "piedecision-standard-4b-v1_2-cal",
            make_cached_jevbench_callable(
                std12_lookup,
                temperature_cal=t_cal_12,
                temperature_by_type=t_by_type_12,
            ),
            JEVBENCH_DIR / "standard_4b_v1_2_cal",
            gold,
            questions,
        )
        models_out["piedecision_standard_4b_v1_2_t1"] = evaluate_from_lookup(
            "piedecision-standard-4b-v1_2-t1",
            make_cached_jevbench_callable(std12_lookup, temperature_cal=1.0),
            JEVBENCH_DIR / "standard_4b_v1_2_t1",
            gold,
            questions,
        )

    # 5. Optional Zero-Shot Qwen3.5-4B baseline if run on Modal
    if zeroshot_scores_path.is_file():
        print("Scoring Qwen3.5-4B Zero-Shot baseline...")
        zs_lookup = load_prompt_scores(zeroshot_scores_path)
        models_out["qwen35_4b_zeroshot"] = evaluate_from_lookup(
            "qwen35-4b-zeroshot",
            make_cached_jevbench_callable(zs_lookup, temperature_cal=1.0),
            JEVBENCH_DIR / "zeroshot_4b",
            gold,
            questions,
        )

    # Load Modal run summaries (for hardware timings & exact USD costs)
    modal_summaries: dict[str, Any] = {}
    for tag in ("tiny_0_8b_v1_1", "standard_4b_v1", "standard_4b_v1_2", "zeroshot_4b"):
        sp = JEVBENCH_DIR / tag / "summary.json"
        if sp.is_file():
            modal_summaries[tag] = json.loads(sp.read_text(encoding="utf-8"))

    # Build combined leaderboard comparison (non-reference open models + our models)
    open_models = [r for r in leaderboard if not r.get("reference", False)]
    ref_models = [r for r in leaderboard if r.get("reference", False)]

    output = {
        "piedecision_models": models_out,
        "modal_run_summaries": modal_summaries,
        "published_open_models_count": len(open_models),
        "published_leaderboard": open_models,
        "published_references": ref_models,
    }
    out_path = JEVBENCH_DIR / "jevbench_comparison.json"
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote {out_path}\n")

    # Print crisp terminal summary
    print("=== PIEDECISION vs JEVBENCH LEADERBOARD (jevbench-mini / jevbench-240) ===")
    for key, val in models_out.items():
        m = val["jevbench-mini"]
        f = val["jevbench-240"]
        d = m["dimensions"]
        g = m["gold"]
        rank_coh = 1 + sum(1 for r in open_models if r["overall"] > m["overall"])
        rank_acc = 1 + sum(1 for r in open_models if r["accuracy"] > g["accuracy"])
        rank_brier = 1 + sum(1 for r in open_models if r["brier"] < g["brier"])
        print(
            f"{key:30s} | mini={m['overall']*100:5.2f} (240={f['overall']*100:5.2f}) "
            f"[REP={d['REP']*100:4.1f} BAT={d['BAT']*100:5.1f} MEA={d['MEA']*100:4.1f} "
            f"LOG={d['LOG']*100:4.1f} CHO={d['CHO']*100:4.1f}] | "
            f"acc={g['accuracy']*100:5.2f}% brier={g['brier']:.4f} ll={g['log_loss']:.4f} | "
            f"rank(coh/acc/brier)={rank_coh}/{rank_acc}/{rank_brier} of {len(open_models)+1}"
        )


if __name__ == "__main__":
    main()
