# PieDecision

Bilingual (Vietnamese / English) **System One** decision model pipeline for runtime-defined `choice`, `noul`, and `score` schemas, targeting H100 teacher probability extraction and Qwen3.5 LoRA student distillation on Modal.

## Architecture Decisions (v1.2)

- **Prompt Contract (`a1-v1`)**: Canonical UTF-8 JSON or plain-text `state` fenced inside `<state_json>...</state_json>` with closing-tag escaping against prompt injection, concise fixed English wrapper instructions, deterministic SHA-256 permutations, and strict single-token non-merging verification for option codes `A..H`.
- **Distillation Loss (`b2-v1`)**: Masked variable-`K` Forward KL at temperature `T` (`T=2.0`) + cross-entropy (`alpha=0.5`) on gold-labeled rows + **log-space Jensen-Shannon Divergence coupled-pair metamorphic consistency (`lambda_pair=0.25`)** across `marginal_event` (`noul_negation`, `choice_indicator/complement`, `score_cumulative/complement`) and exact logit-space `subset_renorm` (`choice_iia`) + **ordinal Earth Mover's Distance (`lambda_emd=0.15`)** on `Score` rows + auxiliary `valid_mass` regularization (`lambda=0.05`).
- **Training Numerical Safety**: Right-padding + `_forward_last_real_logits(...)` avoids all-masked FlashAttention/SDPA query tiles (`pad_count >= 128`) and aligns 0-based `position_ids` identically with unpadded vLLM serving; fail-fast finiteness guards halt immediately on any non-finite loss or gradient norm.
- **Data Hygiene**: Group-level (`group_id`) split isolation, held-out `schema_family` leakage auditing, deterministic manifests, zero external benchmark contamination, and atomic SHA-256-verified Parquet shards for idempotent Modal resume.

## Project Layout

```text
configs/
  models.json           Pinned Hugging Face revisions, vLLM args, and Modal resources
  experiment.json       A1 prompt, B1/B2 distillation, calibration, and Modal budget configs
  release.json          Frozen v1.2 Standard (4B), v1.1 Tiny (0.8B), T_cal, and Cascade thresholds
docs/superpowers/specs/ Design specifications (including v1.2 b2-v1 design doc)
src/piedecision/
  config.py             Config loaders
  schema.py             Pydantic v2 contract for choice/noul/score requests, samples, and teacher rows
  prompts.py            A1 prompt renderer, deterministic permutations, and code token verifier
  fixtures.py           32 handcrafted bilingual (VI/EN) v0 fixtures (16 choice K=2/3/4/8, 8 noul, 8 score)
  scoring.py            FP32/FP64 vocab logprobs, valid_mass, PriDe debiasing, and B1 NumPy math oracle
  data.py               MASSIVE adapter, 240-sample dev builder, leakage audit, and atomic Parquet shards
  dataset_v1.py         14,800-sample v1 & v1.1 (14-family dynamic Noul) bilingual dataset builders
  dataset_v1_2.py       v1.2 qualitative natural-language Score, rich NLI, and 3,200 coupled b2 pairs builder
  dataset_v1_3.py       v1.3 (b2+) System-2 nuanced base (2k) + 6,400 coupled pairs (4 pair kinds, 10 relations)
  evaluate.py           6-cell schema-family NLL, Brier/MAE/ECE, paired group bootstrap CI, and selection gates
  calibrate.py          Post-hoc scalar & per-type temperature scaling and Wilson-bounded defer policies
  distill.py            Qwen3.5 text-only LoRA resolver, paired micro-batching, and B1/B2/B2+ (log-space JSD + EMD) loss
  serve.py              Stateless DecisionService (GPS 2-perm), 2-tier & 3-tier Cascade (Tiny -> Standard -> Pro)
  systemone.py          TypeSafe / JevBench `POST /v1/systemone` wire handler, validator, and stdlib HTTP server
  jevbench_eval.py      Official JevBench wire adapter, prompt deduplication, cascade runner, and gold metrics
  evalsafe_eval.py      TypeSafe EvalSafe (customer-service) wire adapter and reference-distribution evaluator
jobs/
  common.py             Shared Modal volumes, separated CPU/teacher/train/eval images, cost math, thinking probe
  cache_models.py       CPU-only Modal job to cache pinned HF revisions and prepare v0/v1/v1.1/v1.2 datasets
  label.py              H100! teacher 32-fixture cross-check and resumable sharded Parquet labeling
  train.py              H100! Qwen3.5 LoRA training (Z/S/G/M/H/D/L/B2) with right-padding, paired batching, and resume
  evaluate_release.py   H100! dev/dev_ext/cal_fit/cal_fit_ext/policy scoring, LoRA BF16 merge, and guarded test_locked eval
  benchmark.py          H100!/L4 latency (p50/p95/p99), throughput, VRAM, and USD/1k decision benchmark
  eval_jevbench.py      Modal L4 vLLM evaluator for official JevBench-240 & JevBench-mini suites
  eval_evalsafe.py      Modal L4 vLLM evaluator for typesafeAI/evalsafe-customer-service (3,287 questions)
scripts/
  build_v1_3_dataset.py CPU builder for clean 18,400-row v1.3 (b2+) dataset suite
  label_teacher_local.py Portable Qwen4 BF16 / Qwen3.8 teacher labeler (fast 1/2-perm, System-2 thinking marginals, --jobs-json)
  compare_teachers.py    Head-to-head teacher soft-label benchmark (Qwen4-35B-A3B BF16 vs Qwen3.8-27B on dev/dev_ext_v13)
  colab_train_student.py Standalone Colab/RunPod/local GPU B1/B2/B2+ LoRA trainer (0.8B/4B/9B, QLoRA, resume, merge)
  eval_portable.py       Standalone JevBench, EvalSafe, and 2/3-tier Cascade evaluator (vLLM or HF Transformers)
  serve_systemone.py     Production/Colab HTTP server exposing `POST /v1/systemone` (vLLM or Transformers)
  publish_hf.py          Hugging Face Model Card generator and merged BF16 uploader (with `--dry-run`)
  build_colab_packs.py   SHA-256 verified portable ZIP packager for Google Colab / Drive backup (incl. lightweight G4 pack)
  analyze_jevbench.py    Offline JevBench evaluator, T=1 ablation, and 21-model leaderboard comparison
  analyze_evalsafe.py    Offline EvalSafe 9-model frontier comparison (GPT-5.6, Claude 5, DeepSeek-v4, Jev-1.13)
notebooks/
  PieDecision_Colab_AllInOne.ipynb          Turnkey Colab/RunPod workspace (Tiny v1.2, v1.3 System-2 teacher, 4B v1.3, Pro 9B v1.3)
  PieDecision_Colab_A100_Qwen38_Extract.ipynb Dedicated Colab A100 (80GB) strict Qwen3.8-27B BF16 extraction (reuses 10k shards + 2k thinking K=4)
  PieDecision_Colab_G4_Qwen4_Extract.ipynb  Dedicated Colab G4 (96GB) strict Qwen4-35B-A3B BF16 extraction + teacher comparison only
  PieDecision_Colab_L4_Train_Students.ipynb Dedicated Colab L4 (24GB) 3-tier student training (0.8B/4B BF16, 9B QLoRA) + 3-Tier Cascade
tests/                  Unit & contract test suite (79 tests)
MODEL_CARD.md           v1.2 release model card, JevBench & EvalSafe leaderboards, locked holdout, and L4 benchmarks
```

## Local Setup & Verification (CPU, 0 USD GPU)

```powershell
uv sync --python 3.12 --extra dev --extra modal --extra eval
uv run pytest -v
uv run ruff check src jobs tests scripts
```

## Portable GPU Runbook (Google Colab / RunPod / Vast.ai / Local CUDA — Zero Modal Required)

- **L4-Only Pure-10k `b2+` Workflow (Fastest Start — ZERO A100/G4 Required!):**
  Upload the turnkey `piedecision_l4_pure10k_train_pack.zip` (~4 MB) to `Google Drive/MyDrive/PieDecision/` and open [notebooks/PieDecision_Colab_L4_Train_Students.ipynb](notebooks/PieDecision_Colab_L4_Train_Students.ipynb) on **Colab L4 (24 GB)** (`TRAIN_SOURCE = 'pure10k_bundled'`). Trains **Tiny 0.8B** (BF16), **Standard 4B** (BF16), and **Large 9B** (4-bit NF4 QLoRA + optional CPU-RAM BF16 merge) on `15,444` rows (`10,000` already-labeled `Qwen3.8-27B` BF16 base + `5,444` coupled `b2+` pairs across all 4 coherence families) and benchmarks JevBench + EvalSafe + 3-Tier Cascade directly to Drive.
- **Optional Split A100/G4 Extract + L4 Train Workflow (Full 18,400 rows):**
  1. **Colab A100 (80 GB) — Extract Only:** Open [notebooks/PieDecision_Colab_A100_Qwen38_Extract.ipynb](notebooks/PieDecision_Colab_A100_Qwen38_Extract.ipynb) with `piedecision_a100_qwen38_extract_pack.zip` to extract the extra `2,000` System-2 Thinking Marginals (`K=4`) + `500` `dev_ext_v13`. *(G4 Qwen4-35B-A3B BF16 alternative: [notebooks/PieDecision_Colab_G4_Qwen4_Extract.ipynb](notebooks/PieDecision_Colab_G4_Qwen4_Extract.ipynb)).*
  2. **Colab L4 (24 GB) — Train & Eval 3 Tiers:** Set `TRAIN_SOURCE = 'qwen38_bf16_extract'` (or `'qwen4_bf16_extract'`) in [notebooks/PieDecision_Colab_L4_Train_Students.ipynb](notebooks/PieDecision_Colab_L4_Train_Students.ipynb).
- **General Colab (T4 / L4 / A100) / RunPod:** Open [notebooks/PieDecision_Colab_AllInOne.ipynb](notebooks/PieDecision_Colab_AllInOne.ipynb) or run the standalone scripts directly:

1. **Step 1 — Train Tiny 0.8B v1.2 (`b2-v1`) on bundled v1.2 data (runs on free T4 16GB / L4 / A100):**
   ```bash
   python scripts/colab_train_student.py \
     --student Qwen/Qwen3.5-0.8B --experiment B2 \
     --train-jsonl data/exports/v1_2_bundle/datasets/v1_2/train_full_b2.jsonl \
     --dev-jsonl data/exports/v1_2_bundle/datasets/v1_2/dev.jsonl \
     --extra-dev-jsonl data/exports/v1_2_bundle/datasets/v1_2/dev_ext.jsonl \
     --teacher-parquet-dirs "data/exports/qwen38_bundle/teacher_labels/train_t38_v1/t38-v1-train-01,data/exports/v1_2_bundle/teacher_labels/t38-v12-new-01" \
     --output-dir runs/tiny_0_8b_v1_2 --merge-bf16-dir merged/tiny_0_8b_v1_2 \
     --epochs 2 --micro-batch-size 8 --grad-accum-steps 8 --gradient-checkpointing --resume
   ```
2. **Step 2 — Label `v1_3` with `Qwen3.8-27B` System-2 Thinking Marginals & Train Standard 4B v1.3 (`b2+`):**
   ```bash
   python scripts/label_teacher_local.py \
     --teacher Qwen/Qwen3.8-27B --mode thinking_marginal --rollouts 4 \
     --input-jsonl data/exports/v1_3_bundle/datasets/v1_3/train_base_v13_new.jsonl \
     --output-dir runs/teacher_t38_v13_thinking --backend transformers --load-in-4bit --batch-size 4

   python scripts/colab_train_student.py \
     --student Qwen/Qwen3.5-4B --experiment B2 \
     --train-jsonl data/exports/v1_3_bundle/datasets/v1_3/train_full_b2_plus.jsonl \
     --dev-jsonl data/exports/v1_3_bundle/datasets/v1_3/dev.jsonl \
     --extra-dev-jsonl data/exports/v1_3_bundle/datasets/v1_3/dev_ext_v13.jsonl \
     --teacher-parquet-dirs "data/exports/qwen38_bundle/teacher_labels/train_t38_v1/t38-v1-train-01,data/exports/v1_2_bundle/teacher_labels/t38-v12-new-01,runs/teacher_t38_v13_thinking" \
     --output-dir runs/standard_4b_v1_3 --merge-bf16-dir merged/standard_4b_v1_3 \
     --epochs 2 --micro-batch-size 4 --grad-accum-steps 16 --gradient-checkpointing --resume
   ```
3. **Step 3 — Train Pro 9B v1.3 (`Qwen/Qwen3.5-9B`, `b2+`) & Evaluate JevBench + EvalSafe + 3-Tier Cascade:**
   ```bash
   python scripts/colab_train_student.py \
     --student Qwen/Qwen3.5-9B --experiment B2 --qlora-4bit \
     --train-jsonl data/exports/v1_3_bundle/datasets/v1_3/train_full_b2_plus.jsonl \
     --dev-jsonl data/exports/v1_3_bundle/datasets/v1_3/dev.jsonl \
     --extra-dev-jsonl data/exports/v1_3_bundle/datasets/v1_3/dev_ext_v13.jsonl \
     --teacher-parquet-dirs "data/exports/qwen38_bundle/teacher_labels/train_t38_v1/t38-v1-train-01,data/exports/v1_2_bundle/teacher_labels/t38-v12-new-01,runs/teacher_t38_v13_thinking" \
     --output-dir runs/pro_9b_v1_3 --epochs 2 --micro-batch-size 4 --grad-accum-steps 16 --resume

   python scripts/eval_portable.py --model Qwen/Qwen3.5-9B --adapter-dir runs/pro_9b_v1_3/latest_adapter \
     --tag pro_9b_v1_3 --benchmark both --backend transformers --load-in-4bit
   ```

## Modal Runbook

> All Modal GPU functions pin `min_containers=0`, `max_containers=1`, mount `piedecision-model-cache` read-only, and track billable cost against the 2-hour H100 budget checkpoint.

1. **Prepare v1.2 datasets on CPU (zero GPU cost):**
   ```powershell
   uv run modal run jobs/cache_models.py --models none --no-prepare-datasets --prepare-v1-2
   ```
2. **Label new v1.2 base rows with `Qwen3.8-27B` BF16 on H100!:**
   ```powershell
   uv run modal run jobs/label.py --teacher qwen38_27b --mode label --dataset-version v1_2 --split train_base_new --run-id t38-v12-new-01
   ```
3. **Train Standard 4B v1.2 (`B2`) on H100!:**
   ```powershell
   uv run modal run jobs/train.py --student qwen35_4b --experiment B2 --dataset-version v1_2 --train-split train_full_b2 --dev-split dev --extra-dev-split dev_ext --teacher-labels-relpath "teacher_labels/qwen38_27b/train_pilot/t38-v1-train-01,teacher_labels/qwen38_27b/train_base_new/t38-v12-new-01" --run-id std4b-v12-b2-02 --epochs 2
   ```
4. **Merge LoRA to BF16 & run external OOD benchmarks on Modal L4:**
   ```powershell
   uv run modal run jobs/evaluate_release.py --student qwen35_4b --adapter-relpath train/qwen35_4b/B2_std4b-v12-b2-02/latest_adapter --release-tag standard_4b_v1_2 --mode score_and_merge --dataset-version v1_2
   uv run modal run jobs/eval_jevbench.py --model-key qwen35_4b --merged-model-relpath merged/standard_4b_v1_2 --tag standard_4b_v1_2 --temperature-cal 1.0 --suite jevbench-240
   uv run modal run jobs/eval_evalsafe.py --model-key qwen35_4b --merged-model-relpath merged/standard_4b_v1_2 --tag standard_4b_v1_2 --temperature-cal 1.0
   ```

## Release v1.2 Summary (`Standard 4B v1.2`, `Tiny 0.8B v1.1`, `Auto Cascade`)

See [MODEL_CARD.md](MODEL_CARD.md) and [configs/release.json](configs/release.json) for full tables and ablations:
- **Standard (`Qwen3.5-4B` v1.2, `b2-v1`, `T=1.0`)** 🏆:
  - **Official JevBench (vs. 21 published open-weight System One models):** **#1 / 22 in Gold Accuracy (`89.63%`: `Noul 98.74%`, `Choice 89.69%`, `Score 45.38%`)**, **#1 / 22 in Calibration / Brier (`0.1424`, `Log-Loss 0.2734`)**, **#1 among all 4B models & #2 / 22 overall in Coherence (`81.40` `mini` / `81.64` `240`)**, and **#1 / 22 on `REP` (`87.8`), `MEA` (`63.2`, `+10.0 pts` over v1.1), and `LOG` (`87.9`)**.
  - **TypeSafe EvalSafe Customer Service (`N=3,287`):** **`86.25%`** consensus agreement (`Noul 93.18%`, `Choice 81.48%`, `Score 66.67%` [`+7.59 pts` vs v1.1]), `Brier 0.0986`, `TV 0.1275` — **beating `Claude Haiku 4.5` on `Noul`, `Choice` (`+2.49 pts`), `Brier`, and `TV`** at **8.4× lower cost** (`$0.0556 / 1k q` on Modal L4).
- **Tiny (`Qwen3.5-0.8B` v1.1, `b1-v1`, `T_cal=0.8003`)**: Locked holdout `six_cell_nll = 0.1560`, L4 `p95 = 63.1 ms` (batch=1) / `49.1 dec/s` (batch=16, `$0.0067 / 1k`). **JevBench**: **`72.55`** on `jevbench-240` (**+10.44 pts** over `OpenThai-SystemOne 0.75B`), Gold Acc `82.35%`.
- **Auto Cascade (`Tiny → Standard`)**: v1.1 locked holdout **82.9% Tiny / 17.1% Standard** → **`six_cell_nll = 0.1076`**, Choice **`95.25%`** (`VI 93.5% / EN 97.0%`), Noul Brier **`0.0061`**, ECE **`0.0322`**.
