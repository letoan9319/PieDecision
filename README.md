# PieDecision

Bilingual (English / Vietnamese) **System One decision models** for runtime-defined `noul` (binary truth), `choice` (multi-class selection), and `score` (ordinal rubric) schemas.

Built on `Qwen3.5` (**Apache-2.0**, merged BF16 safetensors), **PieDecision 2** introduces a **Prefill-Only Residual Bilinear Pointer + Cross-Option Architecture (`p2-v1`)** (`max_prompt_tokens = 16384`, unbounded option count `K >= 2`, structurally guaranteed `valid_mass = 1.0`, zero `A..Z` letter-prior bias), alongside `v1.3` (`a1-v1` single-token `Qwen3_5ForCausalLM` logprobs).

---

## Released Models (`PieDecision 2` & `v1.3`)

Evaluated zero-shot (`T = 1.0`, **0% benchmark contamination** — completely disjoint from JevBench cases/domains and TypeSafe EvalSafe workflows):

| Model | Architecture | Base | Params | `jevbench-mini` | `jevbench-240` | `REP` / `BAT` / `MEA` / `LOG` / `CHO` (`240`) | EvalSafe Consensus (`N=3,287`) | EvalSafe Brier |
|---|---|---|---:|---:|---:|---|---:|---:|
| **[PieDecision 2 2B](https://huggingface.co/letoan9319/PieDecision-2-2B)** *(v2 Pointer)* | `PieDecisionPointerModel` (`p2-v1`) | `Qwen/Qwen3.5-2B` | **2.0B** | **79.41** | **79.17** | `80.31` / `100.00` / `49.41` / `80.58` / **`85.56`** | **81.29%** | **0.1658** |
| **[PieDecision-4B-v1.3](https://huggingface.co/letoan9319/PieDecision-4B-v1.3)** *(v1.3 Base)* | `Qwen3_5ForCausalLM` (`a1-v1`) | `Qwen/Qwen3.5-4B` | 4.0B | **82.69** | **82.02** | `86.69` / `100.00` / `64.61` / `87.67` / `71.11` | **84.23%** | **0.1179** |
| **[PieDecision-0.8B-v1.3](https://huggingface.co/letoan9319/PieDecision-0.8B-v1.3)** *(v1.3 Tiny)* | `Qwen3_5ForCausalLM` (`a1-v1`) | `Qwen/Qwen3.5-0.8B` | 0.8B | **73.53** | **72.55** | `76.00` / `100.00` / `44.73` / `72.46` / `69.58` | **75.57%** | **0.2362** |

*See [MODEL_CARD.md](MODEL_CARD.md) for historical `v1.2` / `v1.1` benchmarks, locked bilingual holdout metrics, and NVIDIA L4 latency/cost profiles (`p50 = 60.7–76.9 ms`, `$0.0067–$0.0304 / 1k decisions`).*

---

## Serving on TypeSafe / JevBench `POST /v1/systemone`

> **Important for evaluators:** PieDecision uses the canonical `a1-v1` single-token prompt contract (`enable_thinking=False`, option codes `A..Z`, `logprobs_mode="raw_logprobs"`, `T=1.0`). Please serve the merged BF16 weights through the lightweight `POST /v1/systemone` wrapper below rather than vanilla chat completions.

### Option 1 — Python (`--backend pointer` for PieDecision 2, `--backend vllm` for v1.3)

```bash
git clone -b v2 https://github.com/letoan9319/PieDecision.git
cd PieDecision
pip install -e ".[serve,eval]"

# PieDecision 2 2B (v2 Pointer — unbounded K options, 16k context, CHO = 85.56)
python scripts/serve_systemone.py \
  --model letoan9319/PieDecision-2-2B \
  --model-name piedecision-2-2b \
  --backend pointer \
  --host 0.0.0.0 --port 8000

# Base 4B v1.3 (a1-v1 via vLLM)
python scripts/serve_systemone.py \
  --model letoan9319/PieDecision-4B-v1.3 \
  --model-name piedecision-4b-v1.3 \
  --backend vllm \
  --host 0.0.0.0 --port 8000
```

*(Pass `--backend transformers` if running without `vllm`, e.g., on Colab L4.)*

### Option 2 — Docker (GPU)

```bash
docker build -f Dockerfile.systemone -t piedecision-systemone .

docker run --gpus all -p 8000:8000 \
  -e MODEL_ID=letoan9319/PieDecision-4B-v1.3 \
  -e MODEL_NAME=piedecision-4b-v1.3 \
  piedecision-systemone
```

### Verify with Official `jevbench` CLI

```bash
jevbench check --url http://127.0.0.1:8000/v1/systemone --model piedecision-4b-v1.3
jevbench eval  --url http://127.0.0.1:8000/v1/systemone --model piedecision-4b-v1.3 --suite jevbench-240
```

Supported endpoints:
- `POST /v1/systemone` — TypeSafe / JevBench wire format (`noul`, `choice`, `score`, `2..26` options, unbounded batch size, exact `BAT = 1.0` isolation, optional `Bearer` auth via `--api-key` or `SYSTEMONE_API_KEY`).
- `POST /v1/decide` — Internal strongly-typed PieDecision schema (`DecisionRequest` / `DecisionResponse`).
- `GET /v1/models` and `GET /healthz`.

---

## Architecture & Training Recipe (`a1-v1` + `b2+`)

- **Prompt Contract (`a1-v1`)**: Canonical UTF-8 JSON or plain-text `state` fenced inside `<state_json>...</state_json>` with closing-tag escaping against prompt injection, fixed English wrapper instructions, deterministic SHA-256 permutations during training, and single-token non-merging verification for option codes `A..Z`.
- **Distillation Objective (`b2+`)**: Trained on `15,444` bilingual rows (`10,000` base rows labeled in native BF16 by `Qwen/Qwen3.8-27B` + `5,444` coupled metamorphic pairs across `option_permutation`, `partition_merge`, `subset_renorm`, and `marginal_event`) using:
  - Masked variable-`K` Forward KL (`T=2.0`) + gold Cross-Entropy (`alpha=0.5`)
  - **Log-space Jensen-Shannon Divergence** coupled-pair metamorphic consistency (`lambda_pair=0.25`)
  - **Ordinal Earth Mover's Distance** on `score` rows (`lambda_emd=0.15`)
  - Auxiliary `valid_mass` regularization (`lambda=0.05`)
- **LoRA Merging**: LoRA (`r=16, alpha=32`) applied across Attention, Gated DeltaNet, and MLP projections, then merged cleanly from `best_adapter` into native BF16 safetensors (zero runtime adapter overhead).
- **Training Numerical Safety**: Right-padding + `_forward_last_real_logits(...)` prevents all-masked FlashAttention/SDPA query tiles (`pad_count >= 128`) and matches 0-based `position_ids` identically with unpadded vLLM serving.

---

## Project Layout

```text
Dockerfile.systemone    GPU container (vLLM + FastAPI) exposing POST /v1/systemone
configs/
  models.json           Pinned Hugging Face revisions, vLLM args, and Modal resources
  experiment.json       A1 prompt, B1/B2 distillation, and calibration configs
  release.json          Frozen release metadata and cascade policy thresholds
src/piedecision/
  schema.py             Pydantic v2 contract for choice/noul/score requests and samples
  prompts.py            A1 prompt renderer, deterministic permutations, and code token verifier
  scoring.py            FP32/FP64 vocab logprobs, valid_mass, PriDe debiasing, and math oracle
  distill.py            Qwen3.5 LoRA resolver, paired micro-batching, and B1/B2/B2+ loss
  serve.py              DecisionService, 2/3-tier Cascade, and FastAPI app factory
  systemone.py          TypeSafe / JevBench POST /v1/systemone wire handler and stdlib HTTP server
  jevbench_eval.py      Official JevBench wire adapter, prompt deduplication, and gold metrics
  evalsafe_eval.py      TypeSafe EvalSafe (customer-service) wire adapter and evaluator
  dataset_v1*.py        Bilingual v1 / v1.1 / v1.2 / v1.3 (b2+) dataset builders & leakage audits
scripts/
  serve_systemone.py    Production / Colab HTTP server for POST /v1/systemone (vLLM or Transformers)
  publish_hf.py         Hugging Face Model Card generator and merged BF16 uploader (`--dry-run`)
  colab_train_student.py Portable GPU B1/B2/B2+ LoRA trainer (0.8B / 4B / 9B, resume, BF16 merge)
  eval_portable.py      Portable JevBench, EvalSafe, and 2/3-tier Cascade evaluator
  label_teacher_local.py Portable teacher soft-label extractor (BF16 / System-2 thinking marginals)
  build_v1_3_dataset.py CPU builder for clean v1.3 (b2+) dataset splits
notebooks/
  PieDecision_v2_Colab_L4_Pointer.ipynb   Colab L4 v2-Pointer (2B/0.8B/4B) train & eval
  PieDecision_v2_Colab_TPU_Pointer.ipynb  Colab TPU (v5e-1/v6e-1) v2-Pointer train & eval
  PieDecision_v2_Colab_Publish_HF.ipynb   Colab CPU ($0 GPU) HF Hub Model Card & publisher
  PieDecision_Colab_L4_Train_Students.ipynb Colab L4 v1.3 3-tier student training (0.8B / 4B / 9B)
jobs/                   Optional Modal H100/L4 labeling, training, and benchmarking jobs
tests/                  Unit & contract test suite (89 tests incl. live HTTP `jevbench.check()`)
MODEL_CARD.md           Detailed benchmark tables, ablations, and hardware latency/cost report
```

---

## Local Setup & Verification (CPU)

```bash
uv sync --python 3.12 --extra dev --extra serve --extra eval
uv run pytest -v
uv run ruff check src jobs tests scripts
```

## Portable Training (Google Colab L4)

1. **v2-Pointer (`Qwen/Qwen3.5-2B` / `0.8B` / `4B`)**: Open [notebooks/PieDecision_v2_Colab_L4_Pointer.ipynb](notebooks/PieDecision_v2_Colab_L4_Pointer.ipynb) (Colab L4 24 GB) or [notebooks/PieDecision_v2_Colab_TPU_Pointer.ipynb](notebooks/PieDecision_v2_Colab_TPU_Pointer.ipynb) (Colab TPU `v5e-1` / `v6e-1`).
2. **Publish to Hugging Face Hub ($0 GPU)**: Open [notebooks/PieDecision_v2_Colab_Publish_HF.ipynb](notebooks/PieDecision_v2_Colab_Publish_HF.ipynb) on a free Colab CPU runtime.
3. **v1.3 Baseline (`0.8B`, `4B`, `9B`)**: Open [notebooks/PieDecision_Colab_L4_Train_Students.ipynb](notebooks/PieDecision_Colab_L4_Train_Students.ipynb) on Colab L4 (24 GB) with `TRAIN_SOURCE = 'pure10k_bundled'`.

## License

Released under the **Apache-2.0** license (see [LICENSE](LICENSE)).
