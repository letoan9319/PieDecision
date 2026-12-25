# PieDecision

Bilingual (Vietnamese / English) **System One** decision model pipeline for runtime-defined `choice`, `noul`, and `score` schemas, targeting H100 teacher probability extraction and Qwen3.5 LoRA student distillation on Modal.

## Architecture Decisions (v0)

- **Prompt Contract (`a1-v1`)**: Canonical UTF-8 JSON `state` (`sort_keys=True`) fenced inside `<state_json>...</state_json>` with closing-tag escaping against prompt injection, concise fixed English wrapper instructions, deterministic SHA-256 permutations, and strict single-token non-merging verification for option codes `A..H`.
- **Distillation Loss (`b1-v1`)**: Masked variable-`K` Forward KL at temperature `T` (`T=2.0` default) + cross-entropy (`alpha=0.5`) on gold-labeled rows + auxiliary `valid_mass` regularization (`lambda=0.05`) to prevent LM-head probability mass drift away from valid option tokens, with PriDe debiasing utilities for high-TV teacher slices.
- **Data Hygiene**: Group-level (`group_id`) split isolation, held-out `schema_family` leakage auditing, deterministic manifests, and atomic SHA-256-verified Parquet shards for idempotent Modal resume.

## Project Layout

```text
configs/
  models.json           Pinned Hugging Face revisions, vLLM args, and Modal resources
  experiment.json       A1 prompt, B1 distillation, calibration, and Modal budget configs
src/piedecision/
  config.py             Config loaders
  schema.py             Pydantic v2 contract for choice/noul/score requests, samples, and teacher rows
  prompts.py            A1 prompt renderer, deterministic permutations, and code token verifier
  fixtures.py           32 handcrafted bilingual (VI/EN) v0 fixtures (16 choice K=2/3/4/8, 8 noul, 8 score)
  scoring.py            FP32/FP64 vocab logprobs, valid_mass, PriDe debiasing, and B1 NumPy math oracle
  data.py               MASSIVE adapter, 240-sample dev builder, leakage audit, and atomic Parquet shards
  evaluate.py           6-cell schema-family NLL, Brier/MAE/ECE, paired group bootstrap CI, and selection gates
  calibrate.py          Post-hoc temperature scaling and Wilson-bounded risk-coverage defer policies
  distill.py            Qwen3.5 text-only LoRA target resolver (Attention + Gated DeltaNet + MLP) and PyTorch B1 loss
  serve.py              Stateless DecisionService and optional FastAPI app (POST /v1/decide)
jobs/
  common.py             Shared Modal volumes, separated CPU/teacher/train images, cost math, thinking probe
  cache_models.py       CPU-only Modal job to cache pinned HF revisions and upload Session 1 datasets
  label.py              H100! teacher 32-fixture cross-check and resumable sharded Parquet labeling
  train.py              H100! Qwen3.5 LoRA training (Z/S/G/M/H/D/L) with fla/causal_conv1d check and resume
  benchmark.py          H100!/L4 latency (p50/p95/p99), throughput, VRAM, and USD/1k decision benchmark
tests/                  Unit & contract test suite
```

## Local Setup & Verification (CPU, 0 USD GPU)

```powershell
uv sync --python 3.12 --extra dev --extra modal
uv run pytest -v
uv run ruff check src jobs tests
```

## Modal Runbook

> All Modal GPU functions pin `min_containers=0`, `max_containers=1`, mount `piedecision-model-cache` read-only, and track billable cost against the 2-hour H100 budget checkpoint.

1. **Prepare Session 1 datasets & Volumes on CPU (zero GPU cost):**
   ```powershell
   uv run modal run jobs/cache_models.py --models none --prepare-datasets
   ```
2. **Cache pinned model snapshots on CPU (zero GPU cost):**
   ```powershell
   uv run modal run jobs/cache_models.py --models qwen38_27b --no-prepare-datasets
   ```
3. **Run fast H100! smoke check (K=2, K=8, near-2048 tokens) & 32-fixture cross-check:**
   ```powershell
   uv run modal run jobs/label.py --teacher qwen38_27b --mode smoke --run-id t38-smoke-01
   uv run modal run jobs/label.py --teacher qwen38_27b --mode cross_check --run-id t38-cc-01
   ```
4. **Score 240 dev samples with 2 permutations (resumable Parquet shards):**
   ```powershell
   uv run modal run jobs/label.py --teacher qwen38_27b --mode label --split dev_240 --permutations 2 --run-id t38-dev-01
   ```
5. **Cache student & run zero-shot (`Z`) or sanity check (`S`) on H100!:**
   ```powershell
   uv run modal run jobs/cache_models.py --models qwen35_0_8b --no-prepare-datasets
   uv run modal run jobs/train.py --student qwen35_0_8b --experiment Z --dev-split dev_240 --run-id z-01
   uv run modal run jobs/train.py --student qwen35_0_8b --experiment S --train-split fixtures --dev-split dev_240 --run-id s-01
   ```
6. **Run throughput & cost benchmark:**
   ```powershell
   uv run modal run jobs/benchmark.py --model qwen38_27b --gpu H100 --run-id bench-01
   ```
