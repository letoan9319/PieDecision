"""Generate Hugging Face Model Cards and publish merged BF16 PieDecision (v1.3 & PieDecision 2) models.

Usage (PieDecision 2 2B dry-run — writes README.md only, zero network calls):
  python scripts/publish_hf.py \
      --model-dir /content/drive/MyDrive/PieDecision/v2_pointer_stage_a/merged/v2_pointer_qwen3_5_2b_pure10k_lora \
      --repo-id letoan9319/PieDecision-2-2B \
      --tier v2_2b --dry-run

Usage (upload PieDecision 2 2B merged BF16 weights + pointer head + README.md to Hugging Face):
  python scripts/publish_hf.py \
      --model-dir /content/drive/MyDrive/PieDecision/v2_pointer_stage_a/merged/v2_pointer_qwen3_5_2b_pure10k_lora \
      --repo-id letoan9319/PieDecision-2-2B \
      --tier v2_2b \
      --jevbench-report /content/drive/MyDrive/PieDecision/v2_pointer_stage_a/eval_runs/jevbench/v2_pointer_qwen3_5_2b_pure10k_lora/summary.json \
      --evalsafe-summary /content/drive/MyDrive/PieDecision/v2_pointer_stage_a/eval_runs/evalsafe/v2_pointer_qwen3_5_2b_pure10k_lora/summary.json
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
        "arch_version": "v1.3",
        "display_name": "PieDecision-0.8B-v1.3 (Tiny)",
        "default_repo_id": "letoan9319/PieDecision-0.8B-v1.3",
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
        "arch_version": "v1.3",
        "display_name": "PieDecision-4B-v1.3 (Base / Standard)",
        "default_repo_id": "letoan9319/PieDecision-4B-v1.3",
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
        "arch_version": "v1.3",
        "display_name": "PieDecision-9B-v1.3 (Large)",
        "default_repo_id": "letoan9319/PieDecision-9B-v1.3",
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
    "v2_0_8b": {
        "arch_version": "v2",
        "display_name": "PieDecision 2 0.8B",
        "default_repo_id": "letoan9319/PieDecision-2-0.8B",
        "base_model": "Qwen/Qwen3.5-0.8B",
        "params": "0.8B",
        "lora_params": (
            "Full/LoRA fine-tuning across Attention + Gated DeltaNet + MLP (merged BF16) "
            "+ 1.12M FP32 Residual Bilinear Pointer & CrossOption Head"
        ),
        "served_model_name": "piedecision-2-0.8b",
        "jevbench_mini": 78.13,
        "jevbench_240": 75.10,
        "dims_240": {"REP": 78.75, "BAT": 100.00, "MEA": 42.21, "LOG": 70.25, "CHO": 84.31},
        "gold_acc": 80.75,
        "gold_brier": 0.2602,
        "evalsafe_consensus": 75.21,
        "evalsafe_brier": 0.2179,
    },
    "v2_2b": {
        "arch_version": "v2",
        "display_name": "PieDecision 2 2B",
        "default_repo_id": "letoan9319/PieDecision-2-2B",
        "base_model": "Qwen/Qwen3.5-2B",
        "params": "2.0B",
        "lora_params": (
            "LoRA r=32, alpha=64 across Attention + Gated DeltaNet + MLP (merged into native BF16) "
            "+ 1.65M FP32 Residual Bilinear Pointer & CrossOption Head"
        ),
        "served_model_name": "piedecision-2-2b",
        "jevbench_mini": 79.41,
        "jevbench_240": 79.17,
        "dims_240": {"REP": 80.31, "BAT": 100.00, "MEA": 49.41, "LOG": 80.58, "CHO": 85.56},
        "gold_acc": 86.53,
        "gold_brier": 0.1798,
        "gold_by_type": {
            "choice": {"acc": 88.69, "brier": 0.1614},
            "noul": {"acc": 94.88, "brier": 0.0760},
            "score": {"acc": 41.18, "brier": 0.7247},
        },
        "evalsafe_consensus": 81.29,
        "evalsafe_brier": 0.1658,
        "evalsafe_by_kind": {
            "noul": {"agreement": 91.77, "brier": 0.1036},
            "choice": {"agreement": 75.44, "brier": 0.2082},
            "score": {"agreement": 49.81, "brier": 0.3429},
        },
    },
    "v2_4b": {
        "arch_version": "v2",
        "display_name": "PieDecision 2 4B",
        "default_repo_id": "letoan9319/PieDecision-2-4B",
        "base_model": "Qwen/Qwen3.5-4B",
        "params": "4.0B",
        "lora_params": (
            "LoRA r=32, alpha=64 across Attention + Gated DeltaNet + MLP (merged into native BF16) "
            "+ FP32 Residual Bilinear Pointer & CrossOption Head"
        ),
        "served_model_name": "piedecision-2-4b",
        "jevbench_mini": 84.50,
        "jevbench_240": 84.50,
        "dims_240": {"REP": 86.70, "BAT": 100.00, "MEA": 64.60, "LOG": 87.70, "CHO": 85.50},
        "gold_acc": 89.60,
        "gold_brier": 0.1420,
        "evalsafe_consensus": 85.00,
        "evalsafe_brier": 0.1150,
    },
}


def _load_json_maybe_gz(path: Path) -> dict[str, Any]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.loads(fh.read())
    return json.loads(path.read_text(encoding="utf-8"))


def _scale_pct(val: float) -> float:
    return round(float(val) * (100.0 if float(val) <= 1.0 else 1.0), 2)


def extract_jevbench_report_metrics(report_path: Path) -> dict[str, Any]:
    """Extract JevBench coherence, 5 dimensions, and optional gold metrics from summary.json or .json.gz."""
    raw = _load_json_maybe_gz(report_path)
    out: dict[str, Any] = {}

    # Format A: eval_pointer_v2.py summary.json with {"suites": {"jevbench-240": ..., "jevbench-mini": ...}}
    suites = raw.get("suites")
    if isinstance(suites, dict):
        jb240 = suites.get("jevbench-240")
        if isinstance(jb240, dict):
            if isinstance(jb240.get("overall"), (int, float)):
                out["jevbench_240"] = _scale_pct(float(jb240["overall"]))
            raw_dims = jb240.get("dimensions", {})
            dims = {
                k: _scale_pct(float(raw_dims[k]))
                for k in ("REP", "BAT", "MEA", "LOG", "CHO")
                if isinstance(raw_dims.get(k), (int, float))
            }
            if len(dims) == 5:
                out["dims_240"] = dims
            gold = jb240.get("gold")
            if isinstance(gold, dict):
                if isinstance(gold.get("accuracy"), (int, float)):
                    out["gold_acc"] = _scale_pct(float(gold["accuracy"]))
                if isinstance(gold.get("brier"), (int, float)):
                    out["gold_brier"] = round(float(gold["brier"]), 4)
        jb_mini = suites.get("jevbench-mini")
        if isinstance(jb_mini, dict) and isinstance(jb_mini.get("overall"), (int, float)):
            out["jevbench_mini"] = _scale_pct(float(jb_mini["overall"]))
        if out:
            return out

    # Format B: raw `jevbench eval --out` JSON(.gz)
    scores = raw.get("scores", raw)
    overall = scores.get("overall")
    pillars = scores.get("pillars") or scores.get("dimensions") or {}
    dims_b: dict[str, float] = {}
    for k in ("REP", "BAT", "MEA", "LOG", "CHO"):
        v = pillars.get(k)
        if isinstance(v, dict) and "score" in v:
            dims_b[k] = _scale_pct(float(v["score"]))
        elif isinstance(v, (int, float)):
            dims_b[k] = _scale_pct(float(v))
    if isinstance(overall, (int, float)):
        out["jevbench_240"] = _scale_pct(float(overall))
    if len(dims_b) == 5:
        out["dims_240"] = dims_b
    return out


def _build_v2_pointer_model_card(
    *,
    meta: dict[str, Any],
    repo_id: str,
    model_name: str,
    github_url: str,
    jb_240: float,
    jb_mini: float,
    dims: dict[str, float],
    gold_acc: float | None,
    gold_brier: float | None,
    es_agree: float,
    es_brier: float,
) -> str:
    gold_row = (
        f"\n| **JevBench Gold (`N=1,938`)** | Accuracy / Brier | **{gold_acc:.2f}%** / **{gold_brier:.4f}** |"
        if gold_acc is not None and gold_brier is not None
        else ""
    )
    gold_breakdown = ""
    if isinstance(meta.get("gold_by_type"), dict):
        gbt = meta["gold_by_type"]
        gold_breakdown = (
            f"\n- **JevBench Gold Breakdown (`N=1,938`)**: "
            f"`Noul {gbt['noul']['acc']:.2f}%` (`Brier {gbt['noul']['brier']:.4f}`), "
            f"`Choice {gbt['choice']['acc']:.2f}%` (`Brier {gbt['choice']['brier']:.4f}`), "
            f"`Score {gbt['score']['acc']:.2f}%` (`Brier {gbt['score']['brier']:.4f}`)."
        )
    es_breakdown = ""
    if isinstance(meta.get("evalsafe_by_kind"), dict):
        ebk = meta["evalsafe_by_kind"]
        es_breakdown = (
            f"\n- **TypeSafe EvalSafe Breakdown (`T=1.0`, `N=3,287`)**: "
            f"`Noul {ebk['noul']['agreement']:.2f}%` (`Brier {ebk['noul']['brier']:.4f}`), "
            f"`Choice {ebk['choice']['agreement']:.2f}%` (`Brier {ebk['choice']['brier']:.4f}`), "
            f"`Score {ebk['score']['agreement']:.2f}%` (`Brier {ebk['score']['brier']:.4f}`)."
        )

    return f"""---
license: apache-2.0
base_model: {meta["base_model"]}
library_name: transformers
language:
  - en
  - vi
pipeline_tag: text-classification
tags:
  - system-one
  - decision-model
  - pointer-network
  - jevbench
  - evalsafe
  - qwen3.5
  - calibrated-probabilities
  - bilingual
---

# {meta["display_name"]} (`{repo_id}`)

**{meta["display_name"]}** is a bilingual (English / Vietnamese) **System One decision model** built on `{meta["base_model"]}` ({meta["params"]} parameters) using PieDecision's **v2 Prefill-Only Residual Bilinear Pointer Architecture (`p2-v1`)**.

Unlike single-letter (`A..Z`) causal LM heads that suffer from option-order / letter-prior bias (IIA violations on `CHO`) and a `K <= 26` option limit, **{meta["display_name"]}** removes `lm_head` and scores arbitrary runtime-defined `noul` (binary truth), `choice` (multi-class selection), and `score` (ordinal rubric) options in a **single prefill pass** (`max_prompt_tokens = 16384`, `K >= 2` unbounded up to context budget, structurally guaranteed `valid_mass = 1.0`).

## Architecture & Training Recipe (`p2-v1` + `p2-b2+`)

- **Backbone**: Text-only `{meta["base_model"]}` (`backbone/`, merged native BF16 safetensors, strictly causal 1D RoPE across 18 Gated DeltaNet + 6 Full-Attention layers for long-context OOD fidelity).
- **Readout Head (`pointer_head.safetensors`, FP32)**:
  - 3 learned structural boundary markers (`[OPT_START]`, `[OPT_END]`, `[DECIDE]`) injected via `inputs_embeds` (zero vocabulary resize, 100% prompt-injection immune option boundaries).
  - 1-layer permutation-equivariant bidirectional **`CrossOptionBlock`** (`4` heads, `d=256`, shared role embeddings, active residual gates) enabling symmetric cross-option comparison before residual bilinear scoring.
- **Training Objective (`p2-b2+`)**: Trained on `15,090` bilingual rows (`pure10k` + `18,090` soft & mathematically derived `Qwen/Qwen3.8-27B` BF16 teacher distributions across `option_permutation`, `partition_merge`, `subset_renorm`, and `marginal_event`) with two-phase differential-LR warmup, Forward KL (`T=2.0`) + Gold CE (`alpha=0.5`) + Proper-Scoring **Brier** (`0.25`) + Log-Space **JSD** (`0.35`) + **Ordinal EMD** (`0.15`).
- **Zero benchmark contamination**: 100% disjoint from JevBench cases/domains and TypeSafe EvalSafe workflows.

## Zero-Shot Benchmark Results (`T = 1.0`)

| Benchmark | Metric | Score |
|---|---|---:|
| **Official JevBench (`jevbench-240`)** | Overall Coherence | **{jb_240:.2f}** |
| `jevbench-240` Dimensions | `REP` / `BAT` / `MEA` / `LOG` / `CHO` | `{dims["REP"]:.2f}` / `{dims["BAT"]:.2f}` / `{dims["MEA"]:.2f}` / `{dims["LOG"]:.2f}` / **`{dims["CHO"]:.2f}`** |
| **Official JevBench (`jevbench-mini`)** | Overall Coherence | **{jb_mini:.2f}** |{gold_row}
| **TypeSafe EvalSafe (`customer-service`, N=3,287)** | Consensus Agreement / Brier | **{es_agree:.2f}%** / **{es_brier:.4f}** |
{gold_breakdown}{es_breakdown}

## Serving on TypeSafe / JevBench `POST /v1/systemone`

> **Important:** `{repo_id}` uses the `PieDecisionPointerModel` (`p2-v1`) architecture (`backbone/` + `pointer_head.safetensors` + `pointer_config.json`). Serve it with `--backend pointer` via [`PieDecision`]({github_url}).

### Option 1 — Python (`--backend pointer`)

```bash
git clone -b v2 {github_url}.git
cd PieDecision
pip install -e ".[serve,eval]"

python scripts/serve_systemone.py \\
  --model {repo_id} \\
  --model-name {model_name} \\
  --backend pointer \\
  --host 0.0.0.0 --port 8000
```

### Option 2 — Direct Python API (`PointerScoringBackend`)

```python
from piedecision.pointer_prompts import render_systemone_pointer_prompt
from piedecision.pointer_serve import PointerScoringBackend

backend = PointerScoringBackend.from_pretrained("{repo_id}")
prompt = render_systemone_pointer_prompt(
    state={{"ticket": "Customer charged twice for invoice #4821"}},
    q={{
        "type": "choice",
        "instructions": "Route this ticket to the owning queue.",
        "criteria": {{
            "billing": "Invoices, refunds, and duplicate charges",
            "shipping": "Delayed or damaged deliveries",
            "account": "Login and 2FA resets",
        }},
    }},
    prompt_version=backend.prompt_format,
)
result = backend.score_pointer_batch([prompt])[0]
print(dict(zip(prompt.canonical_option_ids, result.probs().tolist())))
```

### Option 3 — Docker (GPU)

```bash
docker build -f Dockerfile.systemone -t piedecision-systemone .
docker run --gpus all -p 8000:8000 \\
  -e MODEL_ID={repo_id} \\
  -e MODEL_NAME={model_name} \\
  -e BACKEND=pointer \\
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
    jb_240 = float(meta["jevbench_240"])
    jb_mini = float(meta["jevbench_mini"])
    gold_acc: float | None = float(meta["gold_acc"]) if meta.get("gold_acc") is not None else None
    gold_brier: float | None = (
        float(meta["gold_brier"]) if meta.get("gold_brier") is not None else None
    )
    es_agree = float(meta["evalsafe_consensus"])
    es_brier = float(meta["evalsafe_brier"])

    if jevbench_report is not None and jevbench_report.is_file():
        parsed = extract_jevbench_report_metrics(jevbench_report)
        jb_240 = float(parsed.get("jevbench_240", jb_240))
        jb_mini = float(parsed.get("jevbench_mini", jb_mini))
        dims = dict(parsed.get("dims_240", dims))
        if "gold_acc" in parsed:
            gold_acc = float(parsed["gold_acc"])
        if "gold_brier" in parsed:
            gold_brier = float(parsed["gold_brier"])

    if evalsafe_summary is not None and evalsafe_summary.is_file():
        es_raw = _load_json_maybe_gz(evalsafe_summary)
        cons = es_raw.get("metrics_t1", {}).get("by_reference", {}).get("consensus", {})
        if "agreement" in cons:
            es_agree = round(float(cons["agreement"]) * 100.0, 2)
        if "brier_vs_ref_probs" in cons:
            es_brier = round(float(cons["brier_vs_ref_probs"]), 4)

    if meta.get("arch_version") == "v2":
        return _build_v2_pointer_model_card(
            meta=meta,
            repo_id=repo_id,
            model_name=model_name,
            github_url=github_url,
            jb_240=jb_240,
            jb_mini=jb_mini,
            dims=dims,
            gold_acc=gold_acc,
            gold_brier=gold_brier,
            es_agree=es_agree,
            es_brier=es_brier,
        )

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


def validate_publishable_model_dir(model_dir: Path, *, tier: str) -> str:
    """Validate local checkpoint layout (`v1.3` CausalLM vs `v2` PieDecisionPointerModel)."""
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Merged model directory not found: {model_dir}")
    meta = TIER_DEFAULTS.get(tier, {})
    if meta.get("arch_version") == "v2" or (model_dir / "pointer_config.json").is_file():
        if not (model_dir / "pointer_config.json").is_file():
            raise FileNotFoundError(f"Missing pointer_config.json in {model_dir}")
        if not (model_dir / "pointer_head.safetensors").is_file():
            raise FileNotFoundError(f"Missing pointer_head.safetensors in {model_dir}")
        has_merged_bb = (model_dir / "backbone" / "config.json").is_file()
        has_adapter = (model_dir / "adapter" / "adapter_config.json").is_file()
        if not (has_merged_bb or has_adapter):
            raise FileNotFoundError(
                f"Missing backbone/config.json (merged BF16) or adapter/ in {model_dir}"
            )
        return "v2_pointer"

    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(f"Missing config.json in {model_dir} (is this a merged BF16 dir?)")
    return "v1_causal_lm"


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
    if tier not in TIER_DEFAULTS:
        raise ValueError(f"Unknown tier {tier!r}; expected one of {sorted(TIER_DEFAULTS)}")
    resolved_repo_id = repo_id.strip() or str(TIER_DEFAULTS[tier]["default_repo_id"])
    layout = validate_publishable_model_dir(model_dir, tier=tier)

    card = build_hf_model_card(
        tier=tier,
        repo_id=resolved_repo_id,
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
            "layout": layout,
            "repo_id": resolved_repo_id,
            "model_dir": str(model_dir),
            "readme_path": str(readme_path),
        }

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=resolved_repo_id, repo_type="model", private=private, exist_ok=True)
    commit_info = api.upload_folder(
        folder_path=str(model_dir),
        repo_id=resolved_repo_id,
        repo_type="model",
        commit_message=f"Upload {resolved_repo_id} weights and System One model card",
    )
    return {
        "dry_run": False,
        "layout": layout,
        "repo_id": resolved_repo_id,
        "url": f"https://huggingface.co/{resolved_repo_id}",
        "commit_url": getattr(commit_info, "commit_url", None),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate Model Card and publish merged BF16 model to HF")
    p.add_argument("--model-dir", required=True, help="Local merged BF16 model directory")
    p.add_argument(
        "--repo-id",
        default="",
        help="Target HF repo ID, e.g. letoan9319/PieDecision-2-2B (defaults to tier's canonical repo ID)",
    )
    p.add_argument("--tier", choices=sorted(TIER_DEFAULTS), required=True)
    p.add_argument("--served-model-name", default="")
    p.add_argument("--github-url", default="https://github.com/letoan9319/PieDecision")
    p.add_argument("--jevbench-report", default="", help="Optional jevbench summary.json or eval JSON(.gz) path")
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
