"""Generate Hugging Face Model Cards and publish merged BF16 PieDecision models.

Usage (dry-run — writes README.md only, zero network calls):
  python scripts/publish_hf.py \
      --model-dir /content/drive/MyDrive/PieDecision/pure10k_bundled/merged/standard_4b_v1_3 \
      --repo-id letoan9319/PieDecision-4B-v1.3 \
      --tier standard_4b --dry-run

Usage (upload merged BF16 weights + README.md to Hugging Face):
  python scripts/publish_hf.py \
      --model-dir /content/drive/MyDrive/PieDecision/pure10k_bundled/merged/standard_4b_v1_3 \
      --repo-id letoan9319/PieDecision-4B-v1.3 \
      --tier standard_4b \
      --jevbench-report /content/drive/MyDrive/PieDecision/pure10k_bundled/http_verify/jevbench_4b_http.json
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

TIER_DEFAULTS: dict[str, dict[str, Any]] = {
    "tiny_0_8b": {
        "display_name": "PieDecision-0.8B-v1.3 (Tiny)",
        "base_model": "Qwen/Qwen3.5-0.8B",
        "params": "0.8B",
        "lora_params": "10.8M (r=16, alpha=32 across Attention + Gated DeltaNet + MLP)",
        "served_model_name": "piedecision-0.8b-v1.3",
        "jevbench_mini": 73.53,
        "jevbench_240": 72.55,
        "dims_240": {"REP": 76.00, "BAT": 100.00, "MEA": 44.73, "LOG": 72.46, "CHO": 69.58},
        "evalsafe_consensus": 75.57,
        "evalsafe_brier": 0.2362,
    },
    "standard_4b": {
        "display_name": "PieDecision-4B-v1.3 (Base / Standard)",
        "base_model": "Qwen/Qwen3.5-4B",
        "params": "4.0B",
        "lora_params": "32.5M (r=16, alpha=32 across Attention + Gated DeltaNet + MLP)",
        "served_model_name": "piedecision-4b-v1.3",
        "jevbench_mini": 82.69,
        "jevbench_240": 82.02,
        "dims_240": {"REP": 86.69, "BAT": 100.00, "MEA": 64.61, "LOG": 87.67, "CHO": 71.11},
        "evalsafe_consensus": 84.23,
        "evalsafe_brier": 0.1179,
    },
    "large_9b": {
        "display_name": "PieDecision-9B-v1.3 (Large)",
        "base_model": "Qwen/Qwen3.5-9B",
        "params": "9.0B",
        "lora_params": "49.2M (r=16, alpha=32 across Attention + Gated DeltaNet + MLP)",
        "served_model_name": "piedecision-9b-v1.3",
        "jevbench_mini": 83.83,
        "jevbench_240": 84.30,
        "dims_240": {"REP": 86.64, "BAT": 100.00, "MEA": 68.38, "LOG": 91.46, "CHO": 75.00},
        "evalsafe_consensus": 85.29,
        "evalsafe_brier": 0.1134,
    },
}


def _load_json_maybe_gz(path: Path) -> dict[str, Any]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.loads(fh.read())
    return json.loads(path.read_text(encoding="utf-8"))


def extract_jevbench_report_metrics(report_path: Path) -> dict[str, Any]:
    """Extract overall coherence + 5 dimensions from a saved `jevbench eval --out` JSON(.gz)."""
    raw = _load_json_maybe_gz(report_path)
    scores = raw.get("scores", raw)
    overall = scores.get("overall")
    pillars = scores.get("pillars") or scores.get("dimensions") or {}
    dims: dict[str, float] = {}
    for k in ("REP", "BAT", "MEA", "LOG", "CHO"):
        v = pillars.get(k)
        if isinstance(v, dict) and "score" in v:
            dims[k] = round(float(v["score"]) * 100.0, 2)
        elif isinstance(v, (int, float)):
            dims[k] = round(float(v) * (100.0 if float(v) <= 1.0 else 1.0), 2)
    out: dict[str, Any] = {}
    if isinstance(overall, (int, float)):
        out["jevbench_240"] = round(float(overall) * (100.0 if float(overall) <= 1.0 else 1.0), 2)
    if len(dims) == 5:
        out["dims_240"] = dims
    return out


def build_hf_model_card(
    *,
    tier: str,
    repo_id: str,
    served_model_name: str = "",
    github_url: str = "https://github.com/letoan9319/PieDecision",
    jevbench_report: Path | None = None,
    evalsafe_summary: Path | None = None,
) -> str:
    """Build a Hugging Face README.md model card with YAML metadata and System One serving docs."""
    if tier not in TIER_DEFAULTS:
        raise ValueError(f"Unknown tier {tier!r}; expected one of {sorted(TIER_DEFAULTS)}")
    meta = dict(TIER_DEFAULTS[tier])
    model_name = served_model_name.strip() or meta["served_model_name"]
    dims = dict(meta["dims_240"])
    jb_240 = meta["jevbench_240"]
    jb_mini = meta["jevbench_mini"]
    es_agree = meta["evalsafe_consensus"]
    es_brier = meta["evalsafe_brier"]

    if jevbench_report is not None and jevbench_report.is_file():
        parsed = extract_jevbench_report_metrics(jevbench_report)
        jb_240 = parsed.get("jevbench_240", jb_240)
        dims = parsed.get("dims_240", dims)

    if evalsafe_summary is not None and evalsafe_summary.is_file():
        es_raw = _load_json_maybe_gz(evalsafe_summary)
        cons = es_raw.get("metrics_t1", {}).get("by_reference", {}).get("consensus", {})
        if "agreement" in cons:
            es_agree = round(float(cons["agreement"]) * 100.0, 2)
        if "brier_vs_ref_probs" in cons:
            es_brier = round(float(cons["brier_vs_ref_probs"]), 4)

    return f"""---
license: apache-2.0
base_model: {meta["base_model"]}
language:
  - en
  - vi
pipeline_tag: text-classification
tags:
  - system-one
  - decision-model
  - jevbench
  - evalsafe
  - qwen3.5
  - calibrated-probabilities
  - bilingual
---

# {repo_id} — {meta["display_name"]}

**PieDecision v1.3 (`b2+`)** is a bilingual (English / Vietnamese) **System One decision model** built on `{meta["base_model"]}` (standard `Qwen3_5ForCausalLM` architecture, **merged BF16 safetensors**, zero custom head modifications).

It scores runtime-defined `noul` (binary truth), `choice` (multi-class options), and `score` (ordinal rubric) decisions in a **single forward pass** (`max_tokens=1`, `enable_thinking=False`) by reading raw single-token log-probabilities over canonical option letters `A..Z`.

## Highlights & Zero-Shot Benchmark Results (`T = 1.0`)

- **Zero benchmark contamination**: 100% disjoint from JevBench cases/domains and TypeSafe EvalSafe workflows.
- **Training recipe (`b2+`)**: 15,444 bilingual rows (`10,000` `Qwen/Qwen3.8-27B` native BF16 teacher-labeled base examples + `5,444` coupled metamorphic pairs across `option_permutation`, `partition_merge`, `subset_renorm`, and `marginal_event`) trained with Forward KL (`T=2.0`) + Gold CE + Log-Space JSD coupled-pair consistency + Ordinal Earth Mover's Distance + `valid_mass` regularization (`{meta["lora_params"]}`, merged into native BF16).

| Benchmark | Metric | Score |
|---|---|---:|
| **Official JevBench (`jevbench-240`)** | Overall Coherence | **{jb_240:.2f}** |
| `jevbench-240` Dimensions | `REP` / `BAT` / `MEA` / `LOG` / `CHO` | `{dims["REP"]:.2f}` / `{dims["BAT"]:.2f}` / `{dims["MEA"]:.2f}` / `{dims["LOG"]:.2f}` / `{dims["CHO"]:.2f}` |
| **Official JevBench (`jevbench-mini`)** | Overall Coherence | **{jb_mini:.2f}** |
| **TypeSafe EvalSafe (`customer-service`, N=3,287)** | Consensus Agreement / Brier | **{es_agree:.2f}%** / **{es_brier:.4f}** |

## Serving on TypeSafe / JevBench `POST /v1/systemone`

> **Important:** PieDecision uses the canonical `a1-v1` single-token prompt contract (`enable_thinking=False`, option letters `A..Z`, `logprobs_mode="raw_logprobs"`). Serve it with the lightweight `POST /v1/systemone` wrapper from [`PieDecision`]({github_url}) so JevBench and TypeSafe clients get exact calibrated probabilities.

### Option 1 — Python (`vLLM` recommended for GPU latency, or `transformers`)

```bash
git clone {github_url}.git
cd PieDecision
pip install -e ".[serve,eval]"

python scripts/serve_systemone.py \\
  --model {repo_id} \\
  --model-name {model_name} \\
  --backend vllm \\
  --host 0.0.0.0 --port 8000
```

### Option 2 — Docker (GPU)

```bash
docker build -f Dockerfile.systemone -t piedecision-systemone .
docker run --gpus all -p 8000:8000 \\
  -e MODEL_ID={repo_id} \\
  -e MODEL_NAME={model_name} \\
  piedecision-systemone
```

### Verify with Official `jevbench` CLI

```bash
jevbench check --url http://127.0.0.1:8000/v1/systemone --model {model_name}
jevbench eval  --url http://127.0.0.1:8000/v1/systemone --model {model_name} --suite jevbench-240
```

## License & Attribution

- Weights & code released under **Apache-2.0** (inheriting the base `{meta["base_model"]}` license).
- Source repository, training scripts, and evaluation harness: {github_url}
"""


def publish_model_dir(
    *,
    model_dir: Path,
    repo_id: str,
    tier: str,
    served_model_name: str = "",
    github_url: str = "https://github.com/letoan9319/PieDecision",
    jevbench_report: Path | None = None,
    evalsafe_summary: Path | None = None,
    private: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Write `README.md` into `model_dir` and optionally upload the folder to Hugging Face Hub."""
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Merged model directory not found: {model_dir}")
    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(f"Missing config.json in {model_dir} (is this a merged BF16 dir?)")

    card = build_hf_model_card(
        tier=tier,
        repo_id=repo_id,
        served_model_name=served_model_name,
        github_url=github_url,
        jevbench_report=jevbench_report,
        evalsafe_summary=evalsafe_summary,
    )
    readme_path = model_dir / "README.md"
    readme_path.write_text(card, encoding="utf-8")

    if dry_run:
        return {
            "dry_run": True,
            "repo_id": repo_id,
            "model_dir": str(model_dir),
            "readme_path": str(readme_path),
        }

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    commit_info = api.upload_folder(
        folder_path=str(model_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload {repo_id} merged BF16 weights and System One model card",
    )
    return {
        "dry_run": False,
        "repo_id": repo_id,
        "url": f"https://huggingface.co/{repo_id}",
        "commit_url": getattr(commit_info, "commit_url", None),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate Model Card and publish merged BF16 model to HF")
    p.add_argument("--model-dir", required=True, help="Local merged BF16 model directory")
    p.add_argument("--repo-id", required=True, help="Target HF repo ID, e.g. user/PieDecision-4B-v1.3")
    p.add_argument("--tier", choices=sorted(TIER_DEFAULTS), required=True)
    p.add_argument("--served-model-name", default="")
    p.add_argument("--github-url", default="https://github.com/letoan9319/PieDecision")
    p.add_argument("--jevbench-report", default="", help="Optional jevbench eval JSON(.gz) path")
    p.add_argument("--evalsafe-summary", default="", help="Optional evalsafe summary.json path")
    p.add_argument("--private", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Write README.md only without uploading")
    return p.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    res = publish_model_dir(
        model_dir=Path(args.model_dir),
        repo_id=args.repo_id,
        tier=args.tier,
        served_model_name=args.served_model_name,
        github_url=args.github_url,
        jevbench_report=Path(args.jevbench_report) if args.jevbench_report else None,
        evalsafe_summary=Path(args.evalsafe_summary) if args.evalsafe_summary else None,
        private=args.private,
        dry_run=args.dry_run,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
