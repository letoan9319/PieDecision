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
  release.json          Frozen v1.1 Standard (4B), Tiny (0.8B), T_cal, and Cascade thresholds
src/piedecision/
  config.py             Config loaders
  schema.py             Pydantic v2 contract for choice/noul/score requests, samples, and teacher rows
  prompts.py            A1 prompt renderer, deterministic permutations, and code token verifier
  fixtures.py           32 handcrafted bilingual (VI/EN) v0 fixtures (16 choice K=2/3/4/8, 8 noul, 8 score)
  scoring.py            FP32/FP64 vocab logprobs, valid_mass, PriDe debiasing, and B1 NumPy math oracle
  data.py               MASSIVE adapter, 240-sample dev builder, leakage audit, and atomic Parquet shards
  dataset_v1.py         Full 14,800-sample v1 & v1.1 (14-family dynamic Noul) bilingual dataset builders
  evaluate.py           6-cell schema-family NLL, Brier/MAE/ECE, paired group bootstrap CI, and selection gates
  calibrate.py          Post-hoc temperature scaling and Wilson-bounded risk-coverage defer policies
  distill.py            Qwen3.5 text-only LoRA target resolver (Attention + Gated DeltaNet + MLP) and PyTorch B1 loss
  serve.py              Stateless DecisionService, CascadedDecisionService (Tiny -> Standard), and FastAPI apps
  jevbench_eval.py      Official JevBench wire adapter, prompt deduplication, cascade runner, and gold metrics
jobs/
  common.py             Shared Modal volumes, separated CPU/teacher/train images, cost math, thinking probe
  cache_models.py       CPU-only Modal job to cache pinned HF revisions and prepare v0/v1/v1.1 datasets
  label.py              H100! teacher 32-fixture cross-check and resumable sharded Parquet labeling
  train.py              H100! Qwen3.5 LoRA training (Z/S/G/M/H/D/L) with fla/causal_conv1d check and resume
  evaluate_release.py   H100! dev/cal_fit/policy scoring, LoRA BF16 merge, and guarded test_locked eval
  benchmark.py          H100!/L4 latency (p50/p95/p99), throughput, VRAM, and USD/1k decision benchmark
  eval_jevbench.py      Modal L4 vLLM evaluator for official JevBench-240 & JevBench-mini suites
scripts/
  colab_train_student.py Standalone Google Colab / local GPU LoRA distillation script
  build_colab_packs.py   SHA-256 verified portable ZIP packager for Google Colab / Drive backup
  analyze_jevbench.py    Offline JevBench Cascade evaluator, T=1 ablation, and 21-model leaderboard comparison
notebooks/
  PieDecision_Colab_AllInOne.ipynb Interactive Colab workspace (inference, Cascade, LoRA train, merge, JevBench)
tests/                  Unit & contract test suite
MODEL_CARD.md           v1.1 release model card, locked test results, JevBench comparison, and L4 benchmarks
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
6. **Run throughput & cost benchmark (e.g. merged Standard 4B / Tiny 0.8B on Modal L4):**
   ```powershell
   uv run modal run jobs/benchmark.py --model qwen35_4b --merged-model-relpath merged/standard_4b_v1 --gpu L4 --run-id std4b-l4-01
   uv run modal run jobs/benchmark.py --model qwen35_0_8b --merged-model-relpath merged/tiny_0_8b_v1_1 --gpu L4 --run-id tiny08b-l4-01
   ```

## Release v1.1 Summary (`Standard 4B`, `Tiny 0.8B`, `Auto Cascade`)

See [MODEL_CARD.md](MODEL_CARD.md) and [configs/release.json](configs/release.json) for full locked holdout (`2,400` samples across 3 slices) results, official JevBench comparison vs. 21 open-weight System One models, calibration (`T_cal`), Wilson ≤ 5% defer verification, and NVIDIA L4 deployment latency/cost benchmarks:
- **Standard (`Qwen3.5-4B` LoRA B1 CE+KD)**: Locked holdout `six_cell_nll = 0.1094`, Noul Brier `0.0085`, Score MAE `0.0232` (`100%` within-1), L4 `p95 = 114.7 ms` (517 tok, batch=1). **JevBench**: **`79.58`** on `jevbench-240` (**#2 of 22** open-weight models), **`78.94`** on `jevbench-mini` (**#1 among answer-letter-logit decoders**), Gold Acc **`88.73%`** (**`98.48%`** on unseen Noul).
- **Tiny (`Qwen3.5-0.8B` LoRA B1 CE+KD v1.1)**: Locked holdout `six_cell_nll = 0.1560`, Noul Brier `0.0202`, Score MAE `0.0337` (`100%` within-1), L4 `p95 = 63.1 ms` (batch=1) / `49.1 dec/s` (batch=16, `$0.0067 / 1k`). **JevBench**: **`72.55`** on `jevbench-240` (`71.60` `mini`), **+10.44 pts** over `OpenThai-SystemOne 0.75B`, Gold Acc `82.35%` (`90.67%` Noul).
- **Auto Cascade (`Tiny → Standard`, recommended default)**: Locked holdout **82.9% Tiny / 17.1% Standard** → **`six_cell_nll = 0.1076`**, Choice **`95.25%`** (`VI 93.5% / EN 97.0%`), Noul Brier **`0.0061`**, ECE **`0.0322`**. **JevBench**: **71.9% Tiny**, **`78.35`** (`mini`) / **`77.73`** (`240`), Gold Acc `87.33%`.
