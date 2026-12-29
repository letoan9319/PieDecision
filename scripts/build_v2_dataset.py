"""Build the PieDecision v2_gold_plus dataset locally on CPU ($0 GPU teacher labeling)."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from piedecision.data import load_dataset_jsonl
from piedecision.dataset_v2 import (
    build_v2_gold_plus_dataset,
    fetch_v2_public_gold_sources,
    write_v2_gold_plus_suite,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build PieDecision v2_gold_plus dataset (pure10k + public HF gold + programmatic long-context + MEA/LOG/CHO pairs)."
    )
    p.add_argument(
        "--base-train-jsonl",
        default="data/exports/v1_3_bundle/datasets/v1_3/train_full_b2_plus_pure10k.jsonl",
        help="Base pure10k JSONL path",
    )
    p.add_argument(
        "--exclude-jsonls",
        default=(
            "data/exports/v1_3_bundle/datasets/v1_3/dev.jsonl,"
            "data/exports/v1_3_bundle/datasets/v1_3/dev_ext_v13.jsonl,"
            "data/exports/v1_3_bundle/datasets/v1_3/cal_fit.jsonl,"
            "data/exports/v1_3_bundle/datasets/v1_3/policy.jsonl"
        ),
        help="Comma-separated JSONL paths excluded from overlap/leakage",
    )
    p.add_argument(
        "--out-dir",
        default="data/exports/v2_bundle/datasets/v2",
        help="Output directory for train_v2_gold_plus.jsonl and manifest.json",
    )
    p.add_argument("--seed", type=int, default=202)
    p.add_argument("--cache-dir", default="", help="Optional HF cache dir")
    p.add_argument(
        "--skip-public-hf",
        action="store_true",
        help="Build offline programmatic + exact-gold pairs only (skip HF public downloads)",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    base_path = Path(args.base_train_jsonl)
    if not base_path.is_file():
        raise FileNotFoundError(f"Base train JSONL not found: {base_path}")

    base_samples = load_dataset_jsonl(base_path)
    excluded_samples = []
    for raw_p in args.exclude_jsonls.split(","):
        p_str = raw_p.strip()
        if not p_str:
            continue
        p = Path(p_str)
        if p.is_file():
            excluded_samples.extend(load_dataset_jsonl(p))
        else:
            print(f"[build_v2_dataset] Warning: excluded file not found (skipped): {p}")

    sources = None
    if not args.skip_public_hf:
        print(
            "[build_v2_dataset] Fetching/loading cached public HF gold splits "
            "(boolq, anli, multirc, race, HelpSteer2)...",
            flush=True,
        )
        cache_dir = Path(args.cache_dir) if args.cache_dir else None
        sources = fetch_v2_public_gold_sources(cache_dir=cache_dir)

    rows, manifest = build_v2_gold_plus_dataset(
        base_samples=base_samples,
        sources=sources,
        excluded_samples=excluded_samples,
        seed=args.seed,
    )
    jsonl_path, manifest_path = write_v2_gold_plus_suite(Path(args.out_dir), rows, manifest)
    print(f"[build_v2_dataset] Wrote {len(rows)} rows -> {jsonl_path}")
    print(f"[build_v2_dataset] Wrote manifest -> {manifest_path}")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
