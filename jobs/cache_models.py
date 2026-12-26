"""Modal CPU job to cache pinned Hugging Face model snapshots and prepare verified datasets."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import modal

from jobs.common import (
    DATASETS_DIR,
    DATASETS_VOL,
    MODEL_CACHE_DIR,
    MODEL_CACHE_VOL,
    RUNS_DIR,
    RUNS_VOL,
    cpu_image,
    load_configs_in_container,
    model_snapshot_dir,
    optional_hf_secrets,
)
from piedecision.prompts import DEFAULT_CODES

app = modal.App("piedecision-cache")


def _verify_cached_code_tokens_cpu(target_dir: Path, tokenizer_backend: str) -> dict[str, Any]:
    """Lightweight CPU check of A..H single-token IDs directly from cached tokenizer files."""
    if tokenizer_backend == "hf_tokenizers" and (target_dir / "tokenizer.json").is_file():
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(target_dir / "tokenizer.json"))
        code_ids = {}
        for code in DEFAULT_CODES:
            ids = tok.encode(code, add_special_tokens=False).ids
            if len(ids) != 1:
                raise RuntimeError(f"Expected 1 token for {code!r}, got {ids}")
            code_ids[code] = int(ids[0])
        return {"backend": "hf_tokenizers", "code_token_ids": code_ids}
    return {
        "backend": tokenizer_backend,
        "code_token_ids": None,
        "note": "Verified at runtime via model tokenizer/encoder",
    }


@app.function(
    image=cpu_image(),
    cpu=4.0,
    memory=16384,
    timeout=3600,
    min_containers=0,
    max_containers=1,
    secrets=optional_hf_secrets(),
    volumes={MODEL_CACHE_DIR: MODEL_CACHE_VOL},
)
def cache_model_snapshot(model_key: str) -> dict[str, Any]:
    """Download a pinned Hugging Face revision into the Modal model-cache Volume on CPU."""
    from huggingface_hub import snapshot_download

    MODEL_CACHE_VOL.reload()
    models_cfg, _ = load_configs_in_container()
    if model_key not in models_cfg["models"]:
        raise KeyError(f"Unknown model_key {model_key!r}; available: {list(models_cfg['models'])}")

    spec = models_cfg["models"][model_key]
    repo_id = spec["repo_id"]
    revision = spec["revision"]
    target_dir = model_snapshot_dir(model_key, revision)
    manifest_file = target_dir / ".piedecision_cache_manifest.json"

    t0 = time.perf_counter()
    target_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(target_dir),
    )

    files = [p for p in target_dir.rglob("*") if p.is_file() and p.name != manifest_file.name]
    total_bytes = sum(p.stat().st_size for p in files)
    if not (target_dir / "config.json").is_file():
        raise RuntimeError(f"Cached snapshot at {target_dir} is missing config.json")

    tok_check = _verify_cached_code_tokens_cpu(
        target_dir, str(spec.get("tokenizer_backend", "unknown"))
    )

    elapsed = time.perf_counter() - t0
    manifest = {
        "model_key": model_key,
        "repo_id": repo_id,
        "revision": revision,
        "local_dir": str(target_dir),
        "file_count": len(files),
        "total_bytes": total_bytes,
        "total_gib": round(total_bytes / (1024**3), 3),
        "download_seconds": round(elapsed, 2),
        "tokenizer_check": tok_check,
    }
    manifest_file.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    MODEL_CACHE_VOL.commit()
    return manifest


@app.function(
    image=cpu_image(),
    cpu=2.0,
    memory=8192,
    timeout=900,
    min_containers=0,
    max_containers=1,
    volumes={
        MODEL_CACHE_DIR: MODEL_CACHE_VOL,
        DATASETS_DIR: DATASETS_VOL,
        RUNS_DIR: RUNS_VOL,
    },
)
def prepare_session1_datasets_on_volume(
    include_massive: bool = True,
    seed: int = 17,
) -> dict[str, Any]:
    """Generate, leakage-audit, and persist fixtures (32) + dev_240 (240) on the Datasets Volume."""
    from piedecision.data import (
        audit_split_leakage,
        build_initial_dev_240,
        build_manifest,
        fetch_massive_records,
        load_dataset_jsonl,
        save_dataset_jsonl,
    )
    from piedecision.fixtures import load_v0_fixtures

    DATASETS_VOL.reload()
    RUNS_VOL.reload()
    fixtures = load_v0_fixtures()

    massive_vi = None
    massive_en = None
    massive_status = "disabled"
    if include_massive:
        try:
            massive = fetch_massive_records(locales=("vi-VN", "en-US"), split="train")
            massive_vi = massive["vi-VN"]
            massive_en = massive["en-US"]
            massive_status = f"loaded (vi={len(massive_vi)}, en={len(massive_en)})"
        except Exception as exc:
            massive_status = f"fallback_rule_only ({exc})"

    dev_240 = build_initial_dev_240(seed=seed, massive_vi=massive_vi, massive_en=massive_en)
    audit_split_leakage(fixtures + dev_240, raise_on_error=True)

    out_root = Path(DATASETS_DIR) / "v0"
    fix_path = save_dataset_jsonl(fixtures, out_root / "fixtures.jsonl")
    dev_path = save_dataset_jsonl(dev_240, out_root / "dev_240.jsonl")

    # Read-back verification before committing Volume
    reloaded_fix = load_dataset_jsonl(fix_path)
    reloaded_dev = load_dataset_jsonl(dev_path)
    if len(reloaded_fix) != 32 or len(reloaded_dev) != 240:
        raise RuntimeError(
            f"Read-back count mismatch: fixtures={len(reloaded_fix)}, dev_240={len(reloaded_dev)}"
        )

    fixtures_manifest = build_manifest(reloaded_fix, dataset_name="fixtures_32")
    dev_manifest = build_manifest(
        reloaded_dev,
        dataset_name="dev_240",
        source_notes=f"MASSIVE status: {massive_status}",
    )
    (out_root / "fixtures.manifest.json").write_text(
        json.dumps(fixtures_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_root / "dev_240.manifest.json").write_text(
        json.dumps(dev_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Ensure runs volume root is initialized and writable
    runs_marker = Path(RUNS_DIR) / ".volume_ready.json"
    runs_marker.write_text(
        json.dumps(
            {
                "status": "ready",
                "fixtures_sha256": fixtures_manifest["content_sha256"],
                "dev_240_sha256": dev_manifest["content_sha256"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    DATASETS_VOL.commit()
    RUNS_VOL.commit()
    return {
        "fixtures": fixtures_manifest,
        "dev_240": dev_manifest,
        "massive_status": massive_status,
        "volumes_verified": [
            "piedecision-model-cache",
            "piedecision-datasets",
            "piedecision-runs",
        ],
    }


@app.function(
    image=cpu_image(),
    cpu=4.0,
    memory=16384,
    timeout=1200,
    min_containers=0,
    max_containers=1,
    volumes={
        DATASETS_DIR: DATASETS_VOL,
        RUNS_DIR: RUNS_VOL,
    },
)
def prepare_v1_datasets_on_volume(seed: int = 17) -> dict[str, Any]:
    """Build, leakage-audit, and persist the full 14,800-sample v1 pilot splits on Modal Volume."""
    from piedecision.data import build_manifest, load_dataset_jsonl, save_dataset_jsonl
    from piedecision.dataset_v1 import build_v1_dataset_suite, fetch_v1_external_sources
    from piedecision.fixtures import load_v0_fixtures

    DATASETS_VOL.reload()
    RUNS_VOL.reload()

    sources = fetch_v1_external_sources()
    suite = build_v1_dataset_suite(seed=seed, external_sources=sources)
    fixtures = load_v0_fixtures()

    out_root = Path(DATASETS_DIR) / "v1"
    out_root.mkdir(parents=True, exist_ok=True)
    manifests: dict[str, Any] = {}

    save_dataset_jsonl(fixtures, out_root / "fixtures.jsonl")
    manifests["fixtures"] = build_manifest(fixtures, dataset_name="v1_fixtures_32")

    for split_name, samples in suite.items():
        path = save_dataset_jsonl(samples, out_root / f"{split_name}.jsonl")
        reloaded = load_dataset_jsonl(path)
        if len(reloaded) != len(samples):
            raise RuntimeError(f"Read-back count mismatch for {split_name}: {len(reloaded)} != {len(samples)}")
        m = build_manifest(
            reloaded,
            dataset_name=f"v1_{split_name}",
            extra={
                "gold_samples": sum(1 for s in reloaded if s.gold_id is not None),
                "unlabeled_samples": sum(1 for s in reloaded if s.gold_id is None),
            },
        )
        (out_root / f"{split_name}.manifest.json").write_text(
            json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        manifests[split_name] = m

    master_manifest = {
        "version": "v1",
        "seed": seed,
        "provenance": sources.provenance,
        "splits": manifests,
    }
    (out_root / "v1_provenance_manifest.json").write_text(
        json.dumps(master_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    DATASETS_VOL.commit()
    return master_manifest


@app.function(
    image=cpu_image(),
    cpu=4.0,
    memory=16384,
    timeout=1200,
    min_containers=0,
    max_containers=1,
    volumes={
        DATASETS_DIR: DATASETS_VOL,
        RUNS_DIR: RUNS_VOL,
    },
)
def prepare_v1_1_datasets_on_volume(seed: int = 17) -> dict[str, Any]:
    """Build v1.1 suite (14-family Noul 8k gold train_pilot + frozen v1 eval splits) on Modal Volume."""
    from piedecision.data import build_manifest, load_dataset_jsonl, save_dataset_jsonl
    from piedecision.dataset_v1 import build_v1_1_dataset_suite, fetch_v1_external_sources
    from piedecision.fixtures import load_v0_fixtures

    DATASETS_VOL.reload()
    RUNS_VOL.reload()

    sources = fetch_v1_external_sources()
    suite = build_v1_1_dataset_suite(seed=seed, external_sources=sources)
    fixtures = load_v0_fixtures()

    out_root = Path(DATASETS_DIR) / "v1_1"
    out_root.mkdir(parents=True, exist_ok=True)
    manifests: dict[str, Any] = {}

    save_dataset_jsonl(fixtures, out_root / "fixtures.jsonl")
    manifests["fixtures"] = build_manifest(fixtures, dataset_name="v1_1_fixtures_32")

    for split_name, samples in suite.items():
        path = save_dataset_jsonl(samples, out_root / f"{split_name}.jsonl")
        reloaded = load_dataset_jsonl(path)
        if len(reloaded) != len(samples):
            raise RuntimeError(
                f"Read-back count mismatch for {split_name}: {len(reloaded)} != {len(samples)}"
            )
        m = build_manifest(
            reloaded,
            dataset_name=f"v1_1_{split_name}",
            extra={
                "gold_samples": sum(1 for s in reloaded if s.gold_id is not None),
                "unlabeled_samples": sum(1 for s in reloaded if s.gold_id is None),
            },
        )
        (out_root / f"{split_name}.manifest.json").write_text(
            json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        manifests[split_name] = m

    master_manifest = {
        "version": "v1_1",
        "seed": seed,
        "provenance": sources.provenance,
        "splits": manifests,
    }
    (out_root / "v1_1_provenance_manifest.json").write_text(
        json.dumps(master_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    DATASETS_VOL.commit()
    return master_manifest


@app.function(
    image=cpu_image(),
    cpu=4.0,
    memory=16384,
    timeout=1200,
    min_containers=0,
    max_containers=1,
    volumes={
        DATASETS_DIR: DATASETS_VOL,
        RUNS_DIR: RUNS_VOL,
    },
)
def prepare_v1_2_datasets_on_volume(seed: int = 17) -> dict[str, Any]:
    """Build v1.2 suite (v1 7k core + 3k qualitative prose Score/NLI + 3.2k b2 coupled pairs)."""
    from piedecision.data import (
        audit_split_leakage,
        build_manifest,
        load_dataset_jsonl,
        save_dataset_jsonl,
    )
    from piedecision.dataset_v1_2 import (
        build_v1_2_extension_suite,
        fetch_v1_2_external_sources,
        generate_metamorphic_partners,
    )
    from piedecision.fixtures import load_v0_fixtures

    DATASETS_VOL.reload()
    RUNS_VOL.reload()

    v1_root = Path(DATASETS_DIR) / "v1"
    if not (v1_root / "train_pilot.jsonl").is_file():
        raise FileNotFoundError("v1 datasets missing on volume; run --prepare-v1 first.")

    v1_train_all = load_dataset_jsonl(v1_root / "train_pilot.jsonl")
    v1_train_7k = [s for s in v1_train_all if s.gold_id is not None]
    v1_dev = load_dataset_jsonl(v1_root / "dev.jsonl")
    v1_cal = load_dataset_jsonl(v1_root / "cal_fit.jsonl")
    v1_policy = load_dataset_jsonl(v1_root / "policy.jsonl")
    fixtures = load_v0_fixtures()

    ext_sources = fetch_v1_2_external_sources()
    ext_suite = build_v1_2_extension_suite(
        ext_sources,
        sst5_train_n=800,
        stsb_train_n=600,
        yelp_train_n=600,
        mnli_train_n=400,
        bilingual_prose_train_n=600,
        dev_ext_n=400,
        cal_ext_n=300,
        seed=seed,
    )
    train_base_new = ext_suite["train_base_new"]
    dev_ext = ext_suite["dev_ext"]
    cal_fit_ext = v1_cal + ext_suite["cal_fit_ext"]

    base_train = v1_train_7k + train_base_new
    partners = generate_metamorphic_partners(
        base_train,
        n_noul_neg=1000,
        n_choice_iia=800,
        n_choice_bridge=700,
        n_score_bridge=700,
        seed=seed,
    )
    train_full_b2 = base_train + partners

    # Audit zero cross-split leakage across ALL splits (ignoring intra-train base/partner shares)
    audit_split_leakage(
        train_full_b2 + v1_dev + dev_ext + cal_fit_ext + v1_policy,
        raise_on_error=True,
    )

    out_root = Path(DATASETS_DIR) / "v1_2"
    out_root.mkdir(parents=True, exist_ok=True)
    save_dataset_jsonl(fixtures, out_root / "fixtures.jsonl")

    splits_to_save = {
        "train_base_new": train_base_new,
        "train_full_b2": train_full_b2,
        "dev": v1_dev,
        "dev_ext": dev_ext,
        "cal_fit": v1_cal,
        "cal_fit_ext": cal_fit_ext,
        "policy": v1_policy,
    }
    manifests: dict[str, Any] = {}
    for split_name, samples in splits_to_save.items():
        path = save_dataset_jsonl(samples, out_root / f"{split_name}.jsonl")
        reloaded = load_dataset_jsonl(path)
        if len(reloaded) != len(samples):
            raise RuntimeError(f"Read-back count mismatch for {split_name}")
        m = build_manifest(
            reloaded,
            dataset_name=f"v1_2_{split_name}",
            extra={
                "gold_samples": sum(1 for s in reloaded if s.gold_id is not None),
                "unlabeled_samples": sum(1 for s in reloaded if s.gold_id is None),
                "coupled_partner_samples": sum(
                    1 for s in reloaded if "b2_pair" in (s.metadata or {})
                ),
            },
        )
        (out_root / f"{split_name}.manifest.json").write_text(
            json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        manifests[split_name] = m

    master = {
        "version": "v1_2",
        "seed": seed,
        "provenance": ext_sources.provenance,
        "splits": manifests,
    }
    (out_root / "v1_2_provenance_manifest.json").write_text(
        json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    DATASETS_VOL.commit()
    return master


@app.local_entrypoint()
def main(
    models: str = "qwen38_27b",
    prepare_datasets: bool = True,
    prepare_v1: bool = False,
    prepare_v1_1: bool = False,
    prepare_v1_2: bool = False,
    include_massive: bool = True,
) -> None:
    """CLI entrypoint: e.g. `modal run jobs/cache_models.py --models none --prepare-v1-2`."""
    if prepare_v1_2:
        v12_info = prepare_v1_2_datasets_on_volume.remote()
        print("v1.2 Datasets prepared on Modal Volume:", json.dumps(v12_info, indent=2, ensure_ascii=False))
    elif prepare_v1_1:
        v11_info = prepare_v1_1_datasets_on_volume.remote()
        print("v1.1 Datasets prepared on Modal Volume:", json.dumps(v11_info, indent=2, ensure_ascii=False))
    elif prepare_v1:
        v1_info = prepare_v1_datasets_on_volume.remote()
        print("v1 Datasets prepared on Modal Volume:", json.dumps(v1_info, indent=2, ensure_ascii=False))
    elif prepare_datasets:
        ds_info = prepare_session1_datasets_on_volume.remote(include_massive=include_massive)
        print("Datasets prepared on Modal Volume:", json.dumps(ds_info, indent=2, ensure_ascii=False))

    keys = [m.strip() for m in models.split(",") if m.strip() and m.strip().lower() != "none"]
    for key in keys:
        info = cache_model_snapshot.remote(key)
        print(f"Cached {key}:", json.dumps(info, indent=2))
