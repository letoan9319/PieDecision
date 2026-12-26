# PieDecision v1.1 — Model Card & Release Report

**Release Date:** 2026-12-26  
**Prompt Contract:** `a1-v1` (canonical JSON fenced in `<state_json>...</state_json>`, deterministic `A–H` single-token code permutations, no thinking tokens)  
**Distillation Contract:** `b1-v1` (masked variable-`K` Forward KL at `T=2.0` + gold CE `alpha=0.5` + `valid_mass` regularization `lambda=0.05`)  
**Teacher Model:** `Qwen/Qwen3.8-27B` (`37561816e66b5b9153b1b64c10968c18c1e6f4a0`, BF16, vLLM `raw_logprobs`)  
**Frozen Release Config:** [configs/release.json](configs/release.json)  
**Holdout Status:** `v1_test_locked` (2,400 samples) has been evaluated **once** after freezing weights, `T_cal`, and policies. It is now marked **consumed/viewed**; any future `v2` iteration must construct a fresh holdout split.

---

## 1. Product Tiers

| Tier | Model Backbone (Pinned SHA) | LoRA Targets & Params | Training Data | Frozen `T_cal` | Recommended Role |
|---|---|---|---|---:|---|
| **Standard (`standard`)** | `Qwen/Qwen3.5-4B` (`851bf6e8...`) | Attention + Gated DeltaNet + MLP (`r=16, alpha=32`, 32.5M / 4.24B) | `v1/train_pilot` (7,000 gold + Qwen3.8 soft labels) | `0.6623` | High-precision general bilingual decision engine & fallback tier |
| **Tiny (`tiny`)** | `Qwen/Qwen3.5-0.8B` (`2fc06364...`) | Attention + Gated DeltaNet + MLP (`r=16, alpha=32`, 10.8M / 0.76B) | `v1_1/train_pilot` (8,000 gold incl. 14-family dynamic Noul + Qwen3.8 soft labels) | `0.8003` | Ultra-fast, ultra-low-cost edge/high-throughput tier |
| **Auto Cascade (`auto`)** | `Tiny → Standard` (`CascadedDecisionService`) | Frozen `policy` thresholds (`choice >= 0.961`, `noul <= 0.12 / >= 0.88`, `score >= 0.637`, `valid_mass >= 0.80`) | No extra training | `0.8003` / `0.6623` | **Recommended production default**: 82.9% handled by Tiny, best overall accuracy & NLL |

---

## 2. Final Locked Holdout Results (`v1/test_locked` — 2,400 samples, 50% VI / 50% EN)

### 2.1 Overall (`N = 2,400`, 1,743 independent `group_id`s)

| Mode | `six_cell_nll` (Raw → `T_cal`) | Choice All (VI / EN) | Noul Brier | Score MAE (`within-1`) | Choice ECE | `valid_mass` | `flip_rate` (Choice / All) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Standard (`4B`)** | `0.1269 →` **`0.1094`** | `89.75%` (`82.17% / 97.33%`) | `0.0085` | **`0.0232`** (`100%`) | `0.0366` | `0.9993` | `5.33% / 2.71%` |
| **Tiny (`0.8B`)** | `0.1586 →` `0.1560` | `80.25%` (`81.17% / 79.33%`) | `0.0202` | `0.0337` (`100%`) | `0.1317` | `0.9957` | `5.58% / 3.54%` |
| **Auto Cascade (`Tiny → 4B`)** 🏆 | **`0.1076`** | **`95.25%`** (`93.50% / 97.00%`) | **`0.0061`** | `0.0337` (`100%`) | **`0.0322`** | `0.9970` | 82.9% Tiny / 17.1% 4B |

- **Paired `group_id` Bootstrap (2,000 resamples, 1,743 groups):**
  - `Cascade - Standard`: Noul Brier **`-0.0024`** (`95% CI [-0.0033, -0.0016]`, statistically significant improvement); `six_cell_nll`: `-0.0018` (`95% CI [-0.0185, +0.0114]`).
- **Calibration Impact (`T_cal` fit exclusively on `v1/cal_fit`):**
  - Standard `4B`: `six_cell_nll` `0.1269 → 0.1094`, Noul Brier `0.0167 → 0.0085` (-49%), Score MAE `0.0466 → 0.0232` (-50%), Choice ECE `0.0540 → 0.0366` (-32%).

### 2.2 Breakdown Across the 3 Locked Slices (`800` samples each: 400 VI / 400 EN)

| Slice | Mode | Choice All (VI / EN) | Noul Brier | Score MAE | Tiny Coverage |
|---|---|---:|---:|---:|---:|
| **Slice 1: Seen Schema, New Context** (`MASSIVE test + SIB-200 test + rules`) | Standard 4B | `95.25%` (`95.5 / 95.0`) | `0.0132` | `0.0204` | — |
| | Tiny 0.8B | `94.00%` (`93.5 / 94.5`) | `0.0501` | `0.0320` | — |
| | Auto Cascade | `95.00%` (`95.5 / 94.5`) | **`0.0114`** | `0.0320` | `89.3%` |
| **Slice 2: Novel Schema, Seen Domain** (`escalation / SLA credit / churn risk`) | Standard 4B | `77.75%` (`55.5 / 100.0`) | **`0.0003`** | `0.0327` | — |
| | Tiny 0.8B | `55.25%` (`56.5 / 54.0`) | `0.0010` | `0.0513` | — |
| | Auto Cascade | **`95.00%`** (`90.0 / 100.0`) | `0.0009` | `0.0513` | `72.9%` |
| **Slice 3: Novel Domain & Schema** (`Healthcare / Travel / Contract / Access / MASSIVE novel`) | Standard 4B | **`96.25%`** (`95.5 / 97.0`) | `0.0121` | `0.0167` | — |
| | Tiny 0.8B | `91.50%` (`93.5 / 89.5`) | `0.0093` | `0.0183` | — |
| | Auto Cascade | `95.75%` (`95.0 / 96.5`) | **`0.0060`** | `0.0183` | `86.6%` |

### 2.3 Risk-Coverage Defer Policy Verification on Unseen `test_locked` (Target Wilson 95% UB ≤ 5.0%)

| Tier | Question Type | Coverage (Accepted / Total) | Empirical Error | Wilson 95% UB | Gate (≤ 5%) |
|---|---|---:|---:|---:|---|
| **Standard 4B** | Choice | `69.8%` (`838 / 1,200`) | `1.31%` | `2.34%` | PASS |
| | Noul | `96.3%` (`770 / 800`) | **`0.00%`** | `0.50%` | PASS |
| | Score (`>1` far err) | `97.5%` (`390 / 400`) | **`0.00%`** | `0.98%` | PASS |
| **Tiny 0.8B** | Choice | `70.7%` (`848 / 1,200`) | `2.00%` | `3.19%` | PASS |
| | Noul | `92.8%` (`742 / 800`) | **`0.00%`** | `0.52%` | PASS |
| | Score (`>1` far err) | `100.0%` (`400 / 400`) | **`0.00%`** | `0.95%` | PASS |

---

## 3. Deployment Hardware Benchmark — NVIDIA L4 (24 GB VRAM, Modal `$0.000329/s` all-in)

Benchmarked on merged BF16 safetensors (`merged/standard_4b_v1` & `merged/tiny_0_8b_v1_1`) via vLLM `v0.36.0` (`Qwen3_5ForCausalLM`, `enable_prefix_caching=True`, 20 warm-up requests):

| Tier | Prompt Length | Batch | `p50` (ms) | `p95` (ms) | Throughput (dec/s) | Steady-State USD / 1k decisions |
|---|---:|---:|---:|---:|---:|---:|
| **Standard 4B** | 148 tok | 1 | `76.9` | `554.7`* | `5.10` | `$0.0646` |
| **Standard 4B** | 148 tok | 16 | `454.6` | `469.0` | `35.08` | `$0.0094` |
| **Standard 4B** | 517 tok | 1 | `111.8` | `114.7` | `8.95` | `$0.0368` |
| **Standard 4B** | 517 tok | 16 | `1,486.1` | `1,495.4` | `10.83` | `$0.0304` |
| **Standard 4B** | 2,002 tok | 16 | `895.0` | `895.2` | `18.02` | `$0.0183` |
| **Tiny 0.8B** | 148 tok | 1 | `60.4` | `503.7`* | `5.86` | `$0.0562` |
| **Tiny 0.8B** | 148 tok | 16 | `140.6` | `142.2` | **`113.70`** | **`$0.0029`** |
| **Tiny 0.8B** | 517 tok | 1 | `60.7` | **`63.1`** | `16.46` | `$0.0200` |
| **Tiny 0.8B** | 517 tok | 16 | `326.1` | `327.9` | **`49.09`** | **`$0.0067`** |
| **Tiny 0.8B** | 2,002 tok | 16 | `221.3` | `229.8` | **`72.37`** | **`$0.0046`** |

*\*First `148-tok batch=1` repeat includes one-time Triton JIT shape compilation; steady-state `p50` is `76.9 ms` (4B) and `60.4 ms` (0.8B). Cold container + vLLM engine start on L4 is ~265s (`min_containers >= 1` recommended for latency-sensitive online traffic).*

At 517 tokens (`batch=16`), **Tiny 0.8B** runs **4.53× faster** than Standard 4B (`$0.0067` vs `$0.0304` / 1k). Under **Auto Cascade** (`82.9% Tiny + 17.1% Standard`), effective steady-state compute cost is **`~$0.0119 / 1,000 decisions`** (~**2.6× cheaper than standalone 4B**) while achieving **higher accuracy and lower NLL than standalone 4B**.

---

## 4. External OOD Benchmark — Official JevBench (`jevbench-mini` & `jevbench-240`)

Evaluated zero-shot (no JevBench domains or metamorphic losses in training) with `jevbench==0.1.0` on Modal NVIDIA L4 (merged BF16, vLLM prefix caching, total GPU cost `$0.64` across all tiers), compared against all **21 published open-weight System One models** on [jevbench.github.io](https://jevbench.github.io):

| Model | Params | `jevbench-mini` | `jevbench-240` | `REP` | `BAT` | `MEA` | `LOG` | `CHO` | Gold Acc (`n=1,938`) | Brier | Log-Loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Open-Jev-9B (ref #1 overall)* | 9.7B | *83.85* | *83.90* | *81.9* | *100.0* | *50.2* | *87.1* | *100.0* | *88.44%* | *0.1536* | *0.2878* |
| *JevAny-Qwen-4B pointer (ref #3)* | 4.0B | *79.39* | *78.27* | *81.7* | *100.0* | *52.2* | *78.3* | *84.7* | *88.80%* | *0.1499* | *0.2900* |
| **PieDecision Standard (4B, `T_cal`)** 🏆 | **4.0B** | **78.94** (#4) | **79.58** (#2!) | **85.3** | **100.0** | **53.2** | **85.4** | 70.8 | **88.73%** (#5) | 0.1613 | 0.3652 |
| *PieDecision Standard (4B, `T=1.0`)* | 4.0B | 76.28 | 76.74 | 84.4 | 100.0 | 45.8 | 81.7 | 69.4 | 88.73% | **0.1516** (#6) | **0.3017** |
| *decider-4b v2.1 (ref #1 letter-logit)* | 4.2B | *78.41* | *77.27* | *80.3* | *100.0* | *52.5* | *78.8* | *80.6* | *88.65%* | *0.1516* | *0.2922* |
| **PieDecision Auto Cascade (`0.8B→4B`)** | **0.8B→4B** | **78.35** (#5) | **77.73** | **85.6** | **100.0** | 47.3 | 82.5 | **76.4** | 87.33% | 0.1964 | 0.4517 |
| **PieDecision Tiny (0.8B, `T_cal`)** | **0.8B** | **71.60** | **72.55** | 82.8 | **100.0** | 37.0 | 72.9 | 65.3 | 82.35% | 0.2596 | 0.5440 |
| *OpenThai-SystemOne (ref 0.75B peer)* | 0.75B | *64.19* | *62.11* | *76.9* | *70.8* | *39.7* | *61.3* | *72.2* | *82.43%* | *0.2611* | *0.5045* |
| *jevhome-ettin-1b (ref 1.0B peer)* | 1.0B | *64.06* | *64.79* | *70.3* | *100.0* | *29.2* | *70.8* | *50.0* | *82.28%* | *0.2600* | *0.4756* |

- **Highlights:**
  - **Standard (4B)** ranks **#2 out of 22 models on full `jevbench-240` (`79.58`)** (beating every other 4B model and both 9B answer-letter models), **#1 among all answer-letter-logit decoders**, **#1 in `REP` (`85.3`) and `MEA` (`53.2`)**, and achieves **`98.48%` accuracy (`Brier 0.0287`)** across 1,152 unseen English Noul questions (`88.87%` on Choice, `41.18%` on Score).
  - **Auto Cascade** handles **71.9%** of all JevBench calls on Tiny (`78.7%` Noul, `67.8%` Choice, `42.5%` Score — automatically escalating 57.5% of OOD Score queries to 4B) while scoring `78.35` (`mini`) / `77.73` (`240`).
  - **Tiny (0.8B)** beats every sub-1B and 1B–2B model (`+10.44 pts` over `OpenThai-SystemOne 0.75B` on `jevbench-240`) and reaches `90.67%` accuracy on unseen Noul (`85.49%` on Choice).

---

## 5. Known Limitations & Failure Modes

1. **OOD 0-Indexed Risk/Severity `Score` Rubrics (JevBench Diagnostic):** Because v1/v1.1 trained `Score` solely on 1–5 star product review ratings, both Standard (`41.2%`) and Tiny (`34.9%`) exhibit an upward shift on 0-indexed severity/churn scales (`0..3`). Adding multi-domain 0-indexed risk/severity rubrics + per-type calibration (`T_noul`, `T_choice`, `T_score`) is the top priority for v1.2.
2. **Multi-tier IT escalation phrasing in Vietnamese (`Slice 2`):** On `novel_test_seen_dom_choice_escalation`, standalone Standard 4B scored `100.0%` in English but `55.5%` in Vietnamese (confusing subtle boundaries between `tier1_agent` and `tier2_specialist` when translated). Auto Cascade rescued this to `90.0%` VI / `100.0%` EN (`95.0%` overall), and defer policies automatically caught low-confidence cases (`1.31%` empirical error on accepted Choice).
3. **Observe-Only Rollout Recommended First:** Keep `observe_only=True` during initial production shadow deployment so real traffic calibration (`ECE`) and domain-specific error rates are verified before enabling automated actions.
4. **Strict Context Limit:** Inputs exceeding `2,048` prompt tokens are rejected deterministically with `PROMPT_TOO_LONG` (HTTP `422`) rather than silently truncated.
