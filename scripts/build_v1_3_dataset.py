"""Build the clean v1_3 (b2+) dataset suite locally on CPU ($0 GPU)."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from piedecision.data import load_dataset_jsonl
from piedecision.dataset_v1_2 import fetch_v1_2_external_sources
from piedecision.dataset_v1_3 import build_v1_3_dataset_suite, write_v1_3_suite


def main() -> None:
    p = argparse.ArgumentParser(description="Build PieDecision v1_3 (b2+) dataset locally on CPU.")
    p.add_argument(
        "--v1-2-dir",
        default="data/exports/v1_2_bundle/datasets/v1_2",
        help="Path to local v1_2 dataset directory containing train_full_b2.jsonl, train_base_new.jsonl, dev.jsonl, cal_fit.jsonl, policy.jsonl",
    )
    p.add_argument(
        "--v1-dir",
        default="data/exports/qwen38_bundle/datasets/v1",
        help="Path to local v1 dataset directory containing train_pilot.jsonl",
    )
    p.add_argument(
        "--out-dir",
        default="data/exports/v1_3_bundle/datasets/v1_3",
        help="Output directory for v1_3 JSONLs and manifest",
    )
    p.add_argument("--seed", type=int, default=131)
    args = p.parse_args()

    v12_dir = Path(args.v1_2_dir)
    v1_dir = Path(args.v1_dir)
    out_dir = Path(args.out_dir)

    v1_train_all = load_dataset_jsonl(v1_dir / "train_pilot.jsonl")
    v1_train_gold = [s for s in v1_train_all if s.gold_id is not None]
    v1_2_base_new = load_dataset_jsonl(v12_dir / "train_base_new.jsonl")
    v1_cal_fit = load_dataset_jsonl(v12_dir / "cal_fit.jsonl")

    print(
        f"[v1_3] Loaded reused base: v1_gold={len(v1_train_gold)}, "
        f"v1_2_new={len(v1_2_base_new)}, v1_cal_fit={len(v1_cal_fit)}"
    )
    print("[v1_3] Fetching/loading cached HF sources (SST-5, STS-B, Yelp, MultiNLI)...")
    sources = fetch_v1_2_external_sources()

    splits, manifest = build_v1_3_dataset_suite(
        v1_train_gold=v1_train_gold,
        v1_2_base_new=v1_2_base_new,
        v1_cal_fit=v1_cal_fit,
        sources=sources,
        seed=args.seed,
    )
    write_v1_3_suite(out_dir, splits, manifest)

    # Copy canonical dev / dev_ext / cal_fit / policy splits alongside v1_3 for self-contained portable runs
    for copy_name in ("dev.jsonl", "dev_ext.jsonl", "cal_fit.jsonl", "cal_fit_ext.jsonl", "policy.jsonl"):
        src_file = v12_dir / copy_name
        if src_file.is_file():
            shutil.copy2(src_file, out_dir / copy_name)

    print("[v1_3] Manifest:")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
