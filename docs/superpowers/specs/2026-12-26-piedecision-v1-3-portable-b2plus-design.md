# PieDecision v1.3 (`b2+`) & Portable GPU Suite Design Specification

**Date:** 2026-12-26  
**Target Environments:** Google Colab (A100 40/80GB, L4 24GB, T4 16GB), Kaggle, RunPod/Vast.ai, Local CUDA (zero Modal dependency required).  
**Execution Order (User-Approved 1 → 2 → 3):**
1. **Tiny 0.8B v1.2 (`b2-v1`)** on existing cached `v1_2/train_full_b2` + `Qwen3.8-27B` soft labels (ready to train immediately!).
2. **Standard 4B v1.3 (`b2+`)** on new `v1_3/train_full_b2_plus` with **System-2 Thinking Reasoning Marginals** (`Qwen3.8-27B`) on 2,000 hard/nuanced base rows + 6,400 coupled `b2+` pairs.
3. **Pro 9B v1.3 (`Qwen/Qwen3.5-9B`, `b2+`)** on the same `v1_3` dataset + **3-Tier Cascade (`Tiny 0.8B → Standard 4B → Pro 9B`)**, keeping 100% standard `a1-v1` vLLM compatibility.

---

## 1. Empirical Targets from v1.2 Audit

- **JevBench `CHO` (`68.1` mini / `71.4` 240):** `option_permutation` (`55.8%`), `option_closure` (`57.1%`), `pairwise_iia` (`61.3%`), `remove_option_iia` (`66.2%`), `option_split`/`option_merge` (`77.5–79.6%`).
- **JevBench `MEA` cross-type bridge:** `score_cumulative` (`10.4%`), `score_complement` (`22.1%`), `choice_indicator` (`32.5%`).
- **EvalSafe Customer Service (`86.25%` consensus):**
  - `Score` already `96.1%` within-1 (`far >1 = 3.9%`), gap is exact calibration on nuanced multi-turn rubrics (`urgency 58.8%`, `frustration 60.8%`).
  - `Noul` has `2.1×` more false negatives (`FN=93` vs `FP=44`) on implicit transcript cues (`offers_evidence 70.2%`, `changes_terms 74.4%`).
  - `Choice` gap on close binary/multi-policy disambiguation (`intent_pair 58.1%`, `desired_outcome 75.5%`).

---

## 2. Algorithmic Upgrades (`b2+`)

### 2.1 Expanded Log-Space JSD Coupled-Pair Loss (`src/piedecision/distill.py`)
All 4 coupled-pair families operate strictly in log-probability space with bounded Jensen-Shannon divergence in `[0, ln 2]` and exact analytical Bayes/Kolmogorov teacher derivation (`$0` extra teacher calls):
1. `marginal_event`: `noul_negation`, `choice_indicator`, `choice_complement`, `score_cumulative`, `score_complement`.
2. `subset_renorm`: `remove_option_iia` and `option_closure / pairwise_iia` (down to `K=2`).
3. **`permutation_equivariant` (NEW)**: pairs the exact same `Choice`/`Score` sample under two distinct option permutations (`perm_a != perm_b`), minimizing `JSD(log_p_a || log_p_b)` directly in canonical order.
4. **`partition_merge` (NEW)**: pairs a `K_a`-option question with a coarsened `K_b`-option partition (`merge_groups: tuple[tuple[int, ...], ...]`), minimizing `JSD(logsumexp_groups(log_p_a) || log_p_b)`.

### 2.2 System-2 Thinking Reasoning-Marginal Teacher (`scripts/label_teacher_local.py`)
Grounded in *One Model, Two Speeds: Self-Distilling Reasoning Marginals into Calibrated Decision Modes* (arXiv, Dec 2026):
- For the `2,000` new hard/nuanced `v1_3` base rows (`metadata.teacher_mode == "thinking_marginal"`), `Qwen/Qwen3.8-27B` runs `K_rollouts` (default `4`) sampled thinking chains (`enable_thinking=True`, `temperature=0.6`, `max_thinking_tokens=384`), then extracts exact full-vocab option logprobs at the first token right after `</think>\n` and aggregates probabilities across rollouts + 2 option permutations.
- Captures System-2 multi-step nuance (`urgency`, `frustration`, subtle implicit evidence) into soft calibrated targets distilled into 1-pass System-1 students.
- Supports both full BF16 (`A100 80GB` / `H100`) and 4-bit quantized (`L4 24GB` / `RTX 4090`) execution with atomic Parquet shard resume.

### 2.3 Inference-Time Enhancements (`src/piedecision/serve.py`)
- **Selective 2-Permutation Averaging (GPS-style, EMNLP 2026):** optional `choice_multi_perm_threshold` re-scores borderline `Choice` requests under a reversed option order and averages canonical probabilities.
- **3-Tier Cascade (`ThreeTierCascadedDecisionService`):** `Tiny (0.8B) → Standard (4B) → Pro (9B)` with independent `tiny_to_standard_policy` and `standard_to_pro_policy` gates.

---

## 3. Clean `v1_3` Dataset Composition (`src/piedecision/dataset_v1_3.py`)

Strictly disjoint from `JevBench/jevbench`, `typesafeAI/evalsafe-*`, `XNLI`, `Belebele`, `v1/dev`, `v1/cal_fit`, `v1/policy`, `v1/test_locked`:
- **Reused labeled base (`10,000` rows):** `7,000` `v1` gold core + `3,000` `v1_2` new base (100% teacher labels already downloaded locally!).
- **New `v1_3` System-2 base (`2,000` rows, `train_base_v13_new.jsonl`):**
  - `800` multi-turn/nuanced `Score` (disjoint Yelp/SST-5/STS-B slices + bilingual multi-turn urgency/frustration/risk/quality rubrics, 3/4/5 levels).
  - `600` hard subtle-positive & hard-negative `Noul` (disjoint MultiNLI + bilingual implicit-evidence/policy-shift dialogues, 55% positive to eliminate FN bias).
  - `600` close-pair & multi-policy `Choice` (`K=2` subtle binary pairs + `K=4..8` dense-description routing).
- **Coupled `b2+` partners (`6,400` rows):** `1,000` `option_permutation`, `900` `option_closure (K=2)`, `700` `remove_option_iia`, `800` `partition_merge`, `1,000` `choice_indicator/complement`, `1,200` `score_cumulative/complement` (multi-template phrasings across all thresholds), `800` `noul_negation` (simple + compound).
- **Total `v1_3/train_full_b2_plus`:** `18,400` rows (`6,400` atomic coupled pairs + `5,600` singletons).
- **Held-out validation/calibration:** `v1_3/dev_ext_v13` (`500` rows) and `v1_3/cal_fit_v13` (`1,000` rows).
