"""Build reproducible, SHA-256 verified portable archives for Google Colab & local backup.

Outputs under `data/exports/colab_packs/`:
1. `piedecision_qwen38_data_pack.zip`        -- v0/v1/v1_1/v1_2/v1_3 datasets + Qwen3.8-27B soft labels
2. `piedecision_adapters_pack.zip`           -- LoRA adapters (Standard 4B, Tiny 0.8B, ablations) + release configs & reports
3. `piedecision_colab_all_in_one.zip`        -- Single-file bundle (code, notebooks, scripts, datasets, Parquet teachers, released adapters)
4. `piedecision_a100_qwen38_extract_pack.zip`-- Lightweight (~6 MB) Colab A100 80GB bundle for strict Qwen3.8-27B BF16 extraction + L4 training
5. `piedecision_g4_qwen4_extract_pack.zip`   -- Ultra-lightweight (~4.3 MB) Colab G4 bundle for strict Qwen4-35B-A3B BF16 extraction + L4 training
6. `MANIFEST.json`                           -- File inventory, sizes, and SHA-256 digests for all archives
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPORTS_DIR = REPO_ROOT / "data" / "exports"
RUNS_DIR = REPO_ROOT / "data" / "runs"
OUT_DIR = EXPORTS_DIR / "colab_packs"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def add_path(zf: zipfile.ZipFile, src: Path, arc_prefix: str, records: list[dict[str, Any]]) -> None:
    if not src.exists():
        print(f"  [skip missing] {src}")
        return
    if src.is_file():
        arcname = arc_prefix.replace("\\", "/")
        zf.write(src, arcname=arcname)
        records.append({"arcname": arcname, "bytes": src.stat().st_size, "sha256": sha256_file(src)})
        return
    for p in sorted(src.rglob("*")):
        if not p.is_file():
            continue
        if "__pycache__" in p.parts or p.suffix == ".pyc":
            continue
        rel = p.relative_to(src).as_posix()
        arcname = f"{arc_prefix.rstrip('/')}/{rel}" if arc_prefix else rel
        zf.write(p, arcname=arcname)
        records.append({"arcname": arcname, "bytes": p.stat().st_size, "sha256": sha256_file(p)})


def build_archive(zip_path: Path, entries: list[tuple[Path, str]]) -> dict[str, Any]:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src, arc in entries:
            add_path(zf, src, arc, records)
        manifest_payload = {
            "archive": zip_path.name,
            "created_at_utc": datetime.now(UTC).isoformat(),
            "file_count": len(records),
            "uncompressed_bytes": sum(r["bytes"] for r in records),
            "files": records,
        }
        zf.writestr("ARCHIVE_MANIFEST.json", json.dumps(manifest_payload, indent=2, ensure_ascii=False))
    zip_bytes = zip_path.stat().st_size
    zip_sha = sha256_file(zip_path)
    print(
        f"[built] {zip_path.name}: {len(records)} files, "
        f"{zip_bytes / (1024 * 1024):.2f} MB (sha256={zip_sha[:12]}...)"
    )
    return {
        "filename": zip_path.name,
        "path": str(zip_path),
        "file_count": len(records),
        "uncompressed_bytes": sum(r["bytes"] for r in records),
        "compressed_bytes": zip_bytes,
        "compressed_mb": round(zip_bytes / (1024 * 1024), 2),
        "sha256": zip_sha,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Data + Qwen3.8-27B Teacher Soft Labels Pack (v0/v1/v1.1/v1.2/v1.3)
    data_entries: list[tuple[Path, str]] = [
        (EXPORTS_DIR / "qwen38_colab_ready", "qwen38_colab_ready"),
        (EXPORTS_DIR / "qwen38_bundle" / "datasets", "raw_datasets"),
        (EXPORTS_DIR / "qwen38_bundle" / "teacher_labels", "raw_teacher_parquet"),
        (EXPORTS_DIR / "v1_2_bundle" / "datasets" / "v1_2", "raw_datasets/v1_2"),
        (EXPORTS_DIR / "v1_2_bundle" / "teacher_labels" / "t38-v12-new-01", "raw_teacher_parquet/train_t38_v1_2/t38-v12-new-01"),
        (EXPORTS_DIR / "v1_3_bundle" / "datasets" / "v1_3", "raw_datasets/v1_3"),
        (EXPORTS_DIR / "modal_extra" / "v0", "raw_datasets/v0"),
        (EXPORTS_DIR / "modal_extra" / "qwen4_35b_a3b_fp8_t4-cc-01.json", "cross_check/qwen4_35b_a3b_fp8_t4-cc-01.json"),
    ]
    data_meta = build_archive(OUT_DIR / "piedecision_qwen38_data_pack.zip", data_entries)

    # 2. LoRA Adapters + Release Config + Benchmarks & Reports Pack
    adapters_entries: list[tuple[Path, str]] = [
        (EXPORTS_DIR / "v1_2_bundle" / "adapters" / "standard_4b_v1_2", "adapters/standard_4b_v1_2"),
        (EXPORTS_DIR / "adapters" / "standard_4b_v1", "adapters/standard_4b_v1"),
        (EXPORTS_DIR / "adapters" / "tiny_0_8b_v1_1", "adapters/tiny_0_8b_v1_1"),
        (EXPORTS_DIR / "adapters" / "tiny_0_8b_v1", "adapters/tiny_0_8b_v1"),
        (EXPORTS_DIR / "adapters" / "standard_4b_v1_1", "adapters/standard_4b_v1_1"),
        (EXPORTS_DIR / "modal_extra" / "summaries", "experiment_summaries"),
        (REPO_ROOT / "configs", "configs"),
        (REPO_ROOT / "MODEL_CARD.md", "MODEL_CARD.md"),
        (RUNS_DIR / "benchmarks", "reports/benchmarks"),
        (RUNS_DIR / "release" / "calibration_and_policy_report.json", "reports/release/calibration_and_policy_report.json"),
        (RUNS_DIR / "release" / "test_locked_final_report.json", "reports/release/test_locked_final_report.json"),
        (RUNS_DIR / "jevbench" / "jevbench_comparison.json", "reports/jevbench/jevbench_comparison.json"),
        (RUNS_DIR / "evalsafe" / "evalsafe_comparison.json", "reports/evalsafe/evalsafe_comparison.json"),
    ]
    adapters_meta = build_archive(OUT_DIR / "piedecision_adapters_pack.zip", adapters_entries)

    # 3. Single-file Colab All-in-One Bundle (code + notebook + v1.2/v1.3 datasets + Parquet teachers + released adapters)
    all_in_one_entries: list[tuple[Path, str]] = [
        (REPO_ROOT / "pyproject.toml", "PieDecision/pyproject.toml"),
        (REPO_ROOT / "README.md", "PieDecision/README.md"),
        (REPO_ROOT / "MODEL_CARD.md", "PieDecision/MODEL_CARD.md"),
        (REPO_ROOT / "src", "PieDecision/src"),
        (REPO_ROOT / "configs", "PieDecision/configs"),
        (REPO_ROOT / "scripts", "PieDecision/scripts"),
        (REPO_ROOT / "notebooks", "PieDecision/notebooks"),
        (EXPORTS_DIR / "qwen38_colab_ready", "PieDecision/data/exports/qwen38_colab_ready"),
        (EXPORTS_DIR / "qwen38_bundle" / "teacher_labels" / "train_t38_v1" / "t38-v1-train-01", "PieDecision/data/exports/qwen38_bundle/teacher_labels/train_t38_v1/t38-v1-train-01"),
        (EXPORTS_DIR / "v1_2_bundle" / "datasets" / "v1_2", "PieDecision/data/exports/v1_2_bundle/datasets/v1_2"),
        (EXPORTS_DIR / "v1_2_bundle" / "teacher_labels" / "t38-v12-new-01", "PieDecision/data/exports/v1_2_bundle/teacher_labels/t38-v12-new-01"),
        (EXPORTS_DIR / "v1_3_bundle" / "datasets" / "v1_3", "PieDecision/data/exports/v1_3_bundle/datasets/v1_3"),
        (EXPORTS_DIR / "v1_2_bundle" / "adapters" / "standard_4b_v1_2", "PieDecision/data/exports/adapters/standard_4b_v1_2"),
        (EXPORTS_DIR / "adapters" / "standard_4b_v1", "PieDecision/data/exports/adapters/standard_4b_v1"),
        (EXPORTS_DIR / "adapters" / "tiny_0_8b_v1_1", "PieDecision/data/exports/adapters/tiny_0_8b_v1_1"),
        (EXPORTS_DIR / "modal_extra" / "summaries", "PieDecision/data/exports/summaries"),
        (RUNS_DIR / "benchmarks", "PieDecision/data/runs/benchmarks"),
        (RUNS_DIR / "release" / "calibration_and_policy_report.json", "PieDecision/data/runs/release/calibration_and_policy_report.json"),
        (RUNS_DIR / "release" / "test_locked_final_report.json", "PieDecision/data/runs/release/test_locked_final_report.json"),
        (RUNS_DIR / "jevbench" / "jevbench_comparison.json", "PieDecision/data/runs/jevbench/jevbench_comparison.json"),
        (RUNS_DIR / "evalsafe" / "evalsafe_comparison.json", "PieDecision/data/runs/evalsafe/evalsafe_comparison.json"),
        (RUNS_DIR / "evalsafe" / "standard_4b_v1_2" / "question_scores.jsonl.gz", "PieDecision/data/runs/evalsafe/standard_4b_v1_2/question_scores.jsonl.gz"),
    ]
    all_in_one_meta = build_archive(OUT_DIR / "piedecision_colab_all_in_one.zip", all_in_one_entries)

    # 4. Lightweight Colab A100 80GB Qwen3.8-27B BF16 Extraction Bundle (~6 MB, includes 10k reused BF16 Parquet shards!)
    a100_extract_entries: list[tuple[Path, str]] = [
        (REPO_ROOT / "pyproject.toml", "PieDecision/pyproject.toml"),
        (REPO_ROOT / "README.md", "PieDecision/README.md"),
        (REPO_ROOT / "MODEL_CARD.md", "PieDecision/MODEL_CARD.md"),
        (REPO_ROOT / "src", "PieDecision/src"),
        (REPO_ROOT / "configs", "PieDecision/configs"),
        (REPO_ROOT / "scripts", "PieDecision/scripts"),
        (REPO_ROOT / "notebooks" / "PieDecision_Colab_A100_Qwen38_Extract.ipynb", "PieDecision/notebooks/PieDecision_Colab_A100_Qwen38_Extract.ipynb"),
        (REPO_ROOT / "notebooks" / "PieDecision_Colab_L4_Train_Students.ipynb", "PieDecision/notebooks/PieDecision_Colab_L4_Train_Students.ipynb"),
        (EXPORTS_DIR / "v1_3_bundle" / "datasets" / "v1_3", "PieDecision/data/exports/v1_3_bundle/datasets/v1_3"),
        (EXPORTS_DIR / "qwen38_bundle" / "teacher_labels" / "train_t38_v1" / "t38-v1-train-01", "PieDecision/data/exports/qwen38_bundle/teacher_labels/train_t38_v1/t38-v1-train-01"),
        (EXPORTS_DIR / "v1_2_bundle" / "teacher_labels" / "t38-v12-new-01", "PieDecision/data/exports/v1_2_bundle/teacher_labels/t38-v12-new-01"),
        (EXPORTS_DIR / "qwen38_colab_ready" / "dev_1200_with_qwen38.jsonl", "PieDecision/data/exports/qwen38_colab_ready/dev_1200_with_qwen38.jsonl"),
    ]
    a100_extract_meta = build_archive(OUT_DIR / "piedecision_a100_qwen38_extract_pack.zip", a100_extract_entries)

    # 5. Ultra-lightweight Colab G4 Qwen4-35B-A3B BF16 Extraction Bundle (~4.3 MB, no heavy adapters!)
    g4_extract_entries: list[tuple[Path, str]] = [
        (REPO_ROOT / "pyproject.toml", "PieDecision/pyproject.toml"),
        (REPO_ROOT / "README.md", "PieDecision/README.md"),
        (REPO_ROOT / "MODEL_CARD.md", "PieDecision/MODEL_CARD.md"),
        (REPO_ROOT / "src", "PieDecision/src"),
        (REPO_ROOT / "configs", "PieDecision/configs"),
        (REPO_ROOT / "scripts", "PieDecision/scripts"),
        (REPO_ROOT / "notebooks" / "PieDecision_Colab_G4_Qwen4_Extract.ipynb", "PieDecision/notebooks/PieDecision_Colab_G4_Qwen4_Extract.ipynb"),
        (REPO_ROOT / "notebooks" / "PieDecision_Colab_L4_Train_Students.ipynb", "PieDecision/notebooks/PieDecision_Colab_L4_Train_Students.ipynb"),
        (EXPORTS_DIR / "v1_3_bundle" / "datasets" / "v1_3", "PieDecision/data/exports/v1_3_bundle/datasets/v1_3"),
        (EXPORTS_DIR / "qwen38_colab_ready" / "dev_1200_with_qwen38.jsonl", "PieDecision/data/exports/qwen38_colab_ready/dev_1200_with_qwen38.jsonl"),
    ]
    g4_extract_meta = build_archive(OUT_DIR / "piedecision_g4_qwen4_extract_pack.zip", g4_extract_entries)

    manifest = {
        "release_version": "1.3.2-a100-qwen38-bf16",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "archives": {
            "data_pack": data_meta,
            "adapters_pack": adapters_meta,
            "colab_all_in_one": all_in_one_meta,
            "a100_qwen38_extract_pack": a100_extract_meta,
            "g4_qwen4_extract_pack": g4_extract_meta,
        },
        "notes": {
            "released_standard_adapter": "adapters/standard_4b_v1_2/latest_adapter (Qwen/Qwen3.5-4B, b2-v1, T_cal=1.0)",
            "previous_standard_v1_1_adapter": "adapters/standard_4b_v1/best_adapter (Qwen/Qwen3.5-4B, b1-v1, T_cal=0.6623)",
            "released_tiny_adapter": "adapters/tiny_0_8b_v1_1/best_adapter (Qwen/Qwen3.5-0.8B, b1-v1, T_cal=0.8003)",
            "v1_3_dataset": "PieDecision/data/exports/v1_3_bundle/datasets/v1_3/ (18,400 train_full_b2_plus, 10,000 reused base, 2,000 thinking_marginal base, 6,400 coupled b2+ pairs)",
            "colab_notebook": "PieDecision/notebooks/PieDecision_Colab_AllInOne.ipynb",
            "colab_a100_qwen38_bf16_notebook": "PieDecision/notebooks/PieDecision_Colab_A100_Qwen38_Extract.ipynb",
            "colab_g4_qwen4_bf16_notebook": "PieDecision/notebooks/PieDecision_Colab_G4_Qwen4_Extract.ipynb",
            "colab_l4_train_students_notebook": "PieDecision/notebooks/PieDecision_Colab_L4_Train_Students.ipynb",
        },
    }
    manifest_path = OUT_DIR / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[manifest] wrote {manifest_path}")


if __name__ == "__main__":
    main()
