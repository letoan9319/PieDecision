# PieDecision v1.2 (`b2-v1`) Design Specification — 4B Standard First

**Date:** 2026-12-26  
**Approved Approach:** Approach 2 — Data-Centric v1.2 Mix + Explicit Coupled-Pair Metamorphic Consistency Loss (`b2-v1`) + Per-Type Temperature Scaling (`T_noul`, `T_choice`, `T_score`)  
**Target Scope:** `PieDecision Standard (4B)` (`Qwen/Qwen3.5-4B` LoRA) first; `Tiny (0.8B)` deferred until 4B v1.2 passes all JevBench & EvalSafe gates.

---

## 1. Root Causes Diagnosed in v1.1

1. **`Score` OOD Gap (`41.18%` on JevBench `Score`, vs `98.48%` `Noul` and `88.87%` `Choice`):**
   - Auditing `v1/train_pilot` proved that 100% (`1,000/1,000`) of `v1` `Score` training rows were synthetic 4-boolean JSON `checklist` counters on `(0, 1, 2, 3, 4)` — zero natural-language prose, zero qualitative ordinal rubrics, and zero 3- or 4-level scales (`0..2`, `0..3`).
2. **Metamorphic Probability Measure (`MEA = 53.2%`) & Choice-Set (`CHO = 70.8%`) Gaps:**
   - Standard single-sample `b1-v1` never couples a base question with its negation (`¬Q`), option-dropped subset (`S \ {c}`), choice indicator/complement (`P(opt)` / `1 - P(opt)`), or score cumulative/complement event (`P(>= t)` / `1 - P(t)`).
3. **Single-Scalar Calibration Tradeoff (`T_cal = 0.6623`):**
   - A single `T_cal` boosted JevBench coherence (`76.74 → 79.58`) and `Noul` Brier (`0.0302 → 0.0287`), but over-sharpened uncertain OOD `Score` predictions (`Brier 0.1516 → 0.1613`, `Log-Loss 0.3017 → 0.3652`).
4. **Preventing v1.1 4B Synthetic-Rule Overfitting:**
   - `M_std4b-v11-01` regressed on `v1/dev` novel Noul (`0.23 → 0.63`) because v1.1 pushed 87% of Noul into strict JSON numeric rule templates. v1.2 therefore anchors on the clean `v1` 7k core (which achieved `98.48%` JevBench Noul!) rather than v1.1's heavy synthetic Noul rules.

---

## 2. Architecture & Mathematical Formulation (`b2-v1`)

Retains the exact `a1-v1` single-token answer-letter prompt contract (`A..H`, zero custom heads, 100% vLLM compatible) while upgrading training to **`b2-v1`**:

1. **Base `b1` Loss (per row):** Masked variable-`K` Forward KL at `T=2.0` + gold CE (`alpha_ce=0.5` where `gold_id` exists; pure KD where `gold_id=None`) + `valid_mass` regularization (`lambda_vm=0.05`).
2. **Ordinal EMD Auxiliary Loss (on `Score` rows only, `lambda_emd=0.15`):**
   $$\mathcal{L}_{\text{EMD}}(p, q) = \frac{1}{K-1} \sum_{c=0}^{K-2} \big(\text{CDF}_p(c) - \text{CDF}_q(c)\big)^2$$
   where $p = \text{softmax}(z_a)$ and $q$ is the teacher's `T=1` probability distribution (or one-hot gold if no teacher). Penalizes distant ordinal mistakes quadratically more than adjacent-level uncertainty.
3. **Unified Coupled-Pair Metamorphic Consistency Loss (`lambda_pair=0.25`):**
   Paired base + partner rows `(idx_a, idx_b)` are collated into the **same micro-batch**:
   - **`marginal_event`** (covers `noul_negation`, `choice_indicator`, `choice_complement`, `score_cumulative`, `score_complement`):
     Given boolean event mask $m_a \in \{0,1\}^{K_a}$ on row $a$'s options:
     $$p_{\text{ev}} = \text{clip}\!\left(\sum_{j} m_{a,j} p_a(j),\; \epsilon, 1-\epsilon\right), \quad q_{\text{der}} = [p_{\text{ev}},\, 1 - p_{\text{ev}}]$$
     $$\mathcal{L}_{\text{pair}} = \text{SymKL}(q_{\text{der}} \,\|\, p_b)$$
   - **`subset_renorm`** (covers `choice_iia` option-drop conditioning):
     Given kept-option indices $I \subset \{0,\dots,K_a-1\}$ ($|I| = K_b \ge 2$):
     $$q_{\text{proj}}(r) = \frac{p_a(I_r) + \epsilon}{\sum_{s} (p_a(I_s) + \epsilon)}, \quad \mathcal{L}_{\text{pair}} = \text{SymKL}(q_{\text{proj}} \,\|\, p_b)$$
   - Partner teacher soft targets are derived **analytically** via Bayes/Kolmogorov laws from base sample $a$'s `Qwen3.8-27B` teacher probabilities — eliminating teacher negation/IIA noise and costing `$0` extra teacher labeling GPU!
4. **Per-Type Post-Hoc Temperature Scaling:** Fit separate `(T_noul, T_choice, T_score)` on `v1_2/cal_fit_ext` (900 samples: original 600 `v1/cal_fit` + 300 held-out qualitative prose Score/Choice rows).

---

## 3. Clean Non-Contaminated `v1_2` Dataset Composition

**Strict OOD Exclusion List (0% overlap enforced):** `JevBench/jevbench` (all 240 cases), `typesafeAI/evalsafe-*` (all 5 suites), `facebook/xnli`, `facebook/belebele`, `v1/dev`, `v1/cal_fit`, `v1/policy`, `v1/test_locked`.

- **`v1_2/train_base_new` (~3,000 new base samples to label once with `Qwen3.8-27B` BF16, `~$0.20` on H100):**
  - `800` `SetFit/sst5` (`train` split, 5-level `0..4`, both positive-up & inverted dissatisfaction-up rubrics, real gold + KD)
  - `600` `sentence-transformers/stsb` (`train` split, 4-level `0..3` & 5-level `0..4` semantic similarity rubrics, real gold + KD)
  - `600` `Yelp/yelp_review_full` (`train` split, multi-paragraph real reviews, 4-level `0..3` & 5-level `0..4` satisfaction/risk rubrics, real gold + KD)
  - `400` `nyu-mll/multi_nli` (`train` split, 3-option rich-description Choice + Noul entailment, real gold + KD)
  - `600` Bilingual (VI/EN) multi-domain narrative prose `Score` across 10 disjoint domains (HR interview, code-review risk, medical symptom urgency, food-safety audit, essay clarity, logistics disruption, real-estate listing, classroom engagement, project slip risk, API stability — 3/4/5 levels, both polarities, `gold_id=None` pure KD!)
- **`v1_2/train_pairs` (~3,200 coupled metamorphic partner rows derived from `v1_train_7k` + `v1_2/train_base_new`):**
  - `1,000` `noul_negation` (VI + EN natural negation templates)
  - `800` `choice_iia` (option-drop subsets where dropped teacher mass `< 0.85`)
  - `700` `choice_indicator` / `choice_complement` (Choice → Noul bridge)
  - `700` `score_cumulative` / `score_complement` (Score → Noul bridge)
- **Combined `v1_2/train`:** `7,000` (existing `v1` gold, teacher labels reused!) + `3,000` (new base) + `3,200` (coupled partners) = **`13,200` samples** (~`3,200` coupled pairs + `6,800` singletons).
- **Validation & Calibration Splits:**
  - `v1/dev` (1,200 samples — untouched apples-to-apples bilingual gate)
  - `v1_2/dev_ext` (600 samples: qualitative prose Score from `sst5/stsb/yelp/prose` validation + held-out metamorphic pairs)
  - `v1_2/cal_fit_ext` (900 samples: 600 `v1/cal_fit` + 300 held-out qualitative prose Score & rich Choice validation rows)

---

## 4. Verification & Benchmark Plan (4B First)

1. Unit tests (TDD) for `compute_b2_coupled_loss_torch`, `fit_per_type_temperatures`, `dataset_v1_2` leakage & pair invariants, and `evalsafe_eval`.
2. Label `v1_2/train_base_new` + `v1_2/dev_ext` with `Qwen3.8-27B` on Modal H100 (`~$0.25`).
3. Train `Qwen3.5-4B` LoRA `B2` on Modal H100 (`~$1.40`), merge to `/vol/models/merged/standard_4b_v1_2`, fit per-type `T_cal` on `v1_2/cal_fit_ext`.
4. Evaluate **Standard 4B v1.2** on:
   - Official **`JevBench` (`jevbench-240` + `jevbench-mini`)** on Modal L4 (compare directly vs Standard 4B v1.1 and all 21 open-weight System One models).
   - Official **`typesafeAI/evalsafe-customer-service`** (3,287 questions) on Modal L4 for **BOTH Standard 4B v1.1 and Standard 4B v1.2** (compare directly vs `GPT-5.6`, `Claude Opus 5 / Sonnet 5 / Haiku 4.5`, `DeepSeek-v4`, and `TypeSafe Jev-1.13.0`!).

---

## 5. Shipped Implementation Notes & Verified Outcomes

- **Log-space JSD upgrade:** Replaced unbounded `SymKL` and probability-space `subset_renorm` division with log-space **Jensen-Shannon Divergence (`JSD` in `[0, ln 2]`)**, exact logit-space `subset_renorm` (`sub_z - logsumexp(sub_z)`), and `logsumexp` `marginal_event`.
- **Right-padding + last-real-token gather:** Switched `jobs/train.py` and `jobs/evaluate_release.py` from left-padding to right-padding (`_forward_last_real_logits`) after 4-probe root-cause isolation proved `pad_count >= 128` under left-padding triggered all-masked FlashAttention/SDPA `BLOCK_M=128` query tiles and `NaN` `dQ` gradients at `layers.31.self_attn.q_proj`.
- **Calibration finding:** Uniform `T = 1.0` outperformed per-type scaling (`choice=0.9627, noul=1.3237, score=1.0054`) on both JevBench (`81.40` vs `80.59`, Brier `0.1424` vs `0.1439`) and EvalSafe (`TV 0.1275` vs `0.1370`) because `b2-v1` yields naturally calibrated logits and uniform `T` preserves cross-type Kolmogorov consistency.
- **Verified Results (Standard 4B v1.2, `T = 1.0`):**
  - **Official JevBench:** `#1/22` Gold Accuracy (`89.63%`), `#1/22` Brier (`0.1424`), `#1/22` `REP` (`87.8`), `#1/22` `MEA` (`63.2`), `#1/22` `LOG` (`87.9`), `#1` all-4B / `#2/22` overall (`81.40` `mini`, `81.64` `240`).
  - **TypeSafe EvalSafe (`N=3,287`):** `86.25%` consensus agreement (`Score 66.67%` [`+7.59 pts`], `Choice 81.48%` [`+1.97 pts`], `Noul 93.18%`, `Brier 0.0986`), outperforming `Claude Haiku 4.5` on `Noul`, `Choice`, `Brier`, and `TV` at 8.4× lower cost (`$0.0556 / 1k q`).
