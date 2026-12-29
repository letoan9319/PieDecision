"""Build the template-free, directly cleaned PieDecision v2_3_clean dataset on CPU ($0 GPU)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.colab_train_student import load_teacher_parquet_dirs  # noqa: E402

from piedecision.data import load_dataset_jsonl  # noqa: E402
from piedecision.dataset_v2 import (  # noqa: E402
    build_v2_3_clean_dataset,
    build_v2_4_focused_dataset,
    fetch_v2_public_gold_sources,
    write_v2_3_clean_suite,
)

DEFAULT_TEACHER_DIRS = (
    "data/exports/qwen38_bundle/teacher_labels/train_t38_v1/t38-v1-train-01,"
    "data/exports/v1_2_bundle/teacher_labels/t38-v12-new-01"
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Build template-free PieDecision v2_3_clean dataset: deduplicate pure10k template clones, "
            "clean wrong 27B teacher labels directly inline, convert marginal probes to probe-only, "
            "and append clean public HF gold datasets."
        )
    )
    p.add_argument(
        "--base-train-jsonl",
        default="data/exports/v1_3_bundle/datasets/v1_3/train_full_b2_plus_pure10k.jsonl",
        help="Base pure10k JSONL path",
    )
    p.add_argument(
        "--teacher-parquet-dirs",
        default=DEFAULT_TEACHER_DIRS,
        help="Comma-separated Parquet teacher shard dirs audited & embedded inline when verified",
    )
    p.add_argument(
        "--exclude-jsonls",
        default=(
            "data/exports/v1_3_bundle/datasets/v1_3/dev.jsonl,"
            "data/exports/v1_3_bundle/datasets/v1_3/dev_ext_v13.jsonl,"
            "data/exports/v1_3_bundle/datasets/v1_3/cal_fit_v13.jsonl,"
            "data/exports/v1_3_bundle/datasets/v1_3/policy.jsonl"
        ),
        help="Comma-separated JSONL paths excluded from overlap/leakage",
    )
    p.add_argument(
        "--out-dir",
        default="data/exports/v2_bundle/datasets/v2",
        help="Output directory for train_v2_3_clean.jsonl and manifest_v2_3_clean.json",
    )
    p.add_argument(
        "--profile",
        choices=["v2_4_focused", "v2_3_clean"],
        default="v2_4_focused",
        help="v2_4_focused (cleaned pure10k + HelpSteer2 only, default) or v2_3_clean (+ BoolQ/ANLI/MultiRC/RACE)",
    )
    p.add_argument("--seed", type=int, default=204)
    p.add_argument("--cache-dir", default="", help="Optional HF cache dir")
    p.add_argument(
        "--skip-public-hf",
        action="store_true",
        help="Clean base pure10k only without fetching public HF gold datasets",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    base_path = Path(args.base_train_jsonl)
    if not base_path.is_file():
        raise FileNotFoundError(f"Base train JSONL not found: {base_path}")

    base_samples = load_dataset_jsonl(base_path)
    teacher_logp_map: dict[str, list[float]] = {}
    if args.teacher_parquet_dirs:
        existing_dirs = [
            d.strip() for d in args.teacher_parquet_dirs.split(",") if d.strip() and Path(d.strip()).is_dir()
        ]
        if existing_dirs:
            teacher_logp_map = load_teacher_parquet_dirs(",".join(existing_dirs))
            print(
                f"[build_v2_dataset] Loaded {len(teacher_logp_map)} teacher vectors for direct audit/cleaning",
                flush=True,
            )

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
        only_hs2 = args.profile == "v2_4_focused"
        label = "HelpSteer2 only" if only_hs2 else "boolq, anli, multirc, race, HelpSteer2"
        print(
            f"[build_v2_dataset] Fetching/loading cached public HF gold splits ({label})...",
            flush=True,
        )
        cache_dir = Path(args.cache_dir) if args.cache_dir else None
        sources = fetch_v2_public_gold_sources(cache_dir=cache_dir, only_helpsteer2=only_hs2)

    if args.profile == "v2_4_focused":
        rows, manifest = build_v2_4_focused_dataset(
            base_samples=base_samples,
            teacher_logp_map=teacher_logp_map,
            sources=sources,
            excluded_samples=excluded_samples,
            seed=args.seed,
        )
    else:
        rows, manifest = build_v2_3_clean_dataset(
            base_samples=base_samples,
            teacher_logp_map=teacher_logp_map,
            sources=sources,
            excluded_samples=excluded_samples,
            seed=args.seed,
        )
    jsonl_path, manifest_path = write_v2_3_clean_suite(
        Path(args.out_dir), rows, manifest, suite_name=args.profile
    )
    print(f"[build_v2_dataset] Wrote {len(rows)} rows -> {jsonl_path}")
    print(f"[build_v2_dataset] Wrote manifest -> {manifest_path}")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
