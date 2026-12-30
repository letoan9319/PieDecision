# PieDecision 2 & v1.x — Model Card & Release Report

**Latest Release (`PieDecision 2 2B`):** 2026-12-30 (`letoan9319/PieDecision-2-2B`, `PieDecisionPointerModel`, `p2-v1` + `p2-b2+`, `max_prompt_tokens = 16384`, unbounded `K >= 2` options, `valid_mass = 1.0`)  
**Previous Release (`v1.2` / `v1.3`):** 2026-12-26 (`a1-v1` single-token `A..Z` logprobs, `b2-v1` / `b2+`)  
**Distillation Contract:** `b2-v1` (masked variable-`K` Forward KL at `T=2.0` + gold CE `alpha=0.5` + log-space Jensen-Shannon Divergence coupled-pair metamorphic consistency `lambda_pair=0.25` + ordinal Earth Mover's Distance `lambda_emd=0.15` + `valid_mass` regularization `lambda=0.05`)  
**Teacher Model:** `Qwen/Qwen3.8-27B` (`37561816e66b5b9153b1b64c10968c18c1e6f4a0`, BF16, vLLM `raw_logprobs`)  
**Frozen Release Config:** [configs/release.json](configs/release.json)  
**Holdout Status:** `v1_test_locked` (2,400 samples) was evaluated **once** for v1.1 after freezing weights, `T_cal`, and policies and remains marked **consumed/viewed**. Standard 4B v1.2 is evaluated on **disjoint external OOD benchmarks** (**Official JevBench `jevbench-240` + `jevbench-mini`** and **`typesafeAI/evalsafe-customer-service`**, zero benchmark overlap).

---

## 1. Product Tiers

| Tier | Model Backbone (Pinned SHA) | LoRA Targets & Params | Training Data & Objective | Frozen `T_cal` | Recommended Role |
|---|---|---|---|---:|---|
| **Standard (`standard`, v1.2)** 🏆 | `Qwen/Qwen3.5-4B` (`851bf6e8...`) | Attention + Gated DeltaNet + MLP (`r=16, alpha=32`, 32.5M / 4.24B) | `v1_2/train_full_b2` (13,200 rows: 7k v1 gold + 3k qualitative Score/NLI + 3.2k coupled `b2` pairs + Qwen3.8 soft labels, `b2-v1`) | **`1.0`** *(naturally calibrated)* | **Flagship high-precision bilingual System One engine** (#1 Acc / #1 Brier / #1 all-4B on JevBench) |
| **Tiny (`tiny`, v1.1)** | `Qwen/Qwen3.5-0.8B` (`2fc06364...`) | Attention + Gated DeltaNet + MLP (`r=16, alpha=32`, 10.8M / 0.76B) | `v1_1/train_pilot` (8,000 gold incl. 14-family dynamic Noul + Qwen3.8 soft labels, `b1-v1`) | `0.8003` | Ultra-fast, ultra-low-cost edge/high-throughput tier |
| **Auto Cascade (`auto`)** | `Tiny → Standard` (`CascadedDecisionService`) | Frozen `policy` thresholds (`choice >= 0.961`, `noul <= 0.12 / >= 0.88`, `score >= 0.637`, `valid_mass >= 0.80`) | No extra training | `0.8003` / `1.0` | Cost-optimized production cascade: Tiny handles confident calls, escalates hard/OOD queries to Standard 4B |

---

## 2. External OOD Benchmark — Official JevBench (`jevbench-mini` & `jevbench-240`)

Evaluated zero-shot (zero JevBench cases/domains in training) with `jevbench==0.1.0` on Modal NVIDIA L4 (merged BF16, vLLM prefix caching), compared against all **21 published open-weight System One models** on [jevbench.github.io](https://jevbench.github.io):

| Model | Params | `jevbench-mini` | `jevbench-240` | `REP` | `BAT` | `MEA` | `LOG` | `CHO` | Gold Acc (`n=1,938`) | Brier | Log-Loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Open-Jev-9B (ref #1 overall)* | 9.7B | *83.85* | *83.90* | *81.9* | *100.0* | *50.2* | *87.1* | *100.0* | *88.44%* | *0.1536* | *0.2878* |
| **PieDecision Standard (4B) v1.2 (`B2, T=1.0`)** 🏆 | **4.0B** | **81.40** (#2!) | **81.64** (#2!) | **87.8** (#1!) | **100.0** | **63.2** (#1!) | **87.9** (#1!) | 68.1 | **89.63%** (#1!) | **0.1424** (#1!) | **0.2734** |
| *JevAny-Gemma-4B pointer (ref #2 pub)* | 4.0B | *81.20* | *—* | *81.4* | *100.0* | *52.0* | *83.8* | *88.9* | *87.62%* | *0.1565* | *—* |
| *PieDecision Standard (4B) v1.2 (per-type `T`)* | 4.0B | 80.59 (#3) | 80.55 | 87.2 | 100.0 | 60.0 | 86.2 | 69.4 | 89.63% (#1) | 0.1439 (#1) | 0.2804 |
| **PieDecision 2 2B (`letoan9319/PieDecision-2-2B`, `p2-v1`)** 🏆 | **2.0B** | **79.41** | **79.17** | **80.3** | **100.0** | **49.4** | **80.6** | **85.6** | **86.53%** | **0.1798** | **0.3356** |
| *JevAny-Qwen-4B pointer (ref #3 pub)* | 4.0B | *79.39* | *78.27* | *81.7* | *100.0* | *52.2* | *78.3* | *84.7* | *88.80%* | *0.1499* | *0.2900* |
| *PieDecision Standard (4B) v1.1 (`T_cal=0.6623`)* | 4.0B | 78.94 (#4) | 79.58 | 85.3 | 100.0 | 53.2 | 85.4 | 70.8 | 88.73% | 0.1613 | 0.3652 |
| *decider-4b v2.1 (ref)* | 4.2B | *78.41* | *77.27* | *80.3* | *100.0* | *52.5* | *78.8* | *80.6* | *88.65%* | *0.1516* | *0.2922* |
| **PieDecision Auto Cascade (`v1.1 0.8B→4B`)** | **0.8B→4B** | **78.35** | **77.73** | 85.6 | **100.0** | 47.3 | 82.5 | **76.4** | 87.33% | 0.1964 | 0.4517 |
| *Jebadiah 9B v2 (ref #1 pub Brier)* | 9.0B | *76.91* | *—* | *79.2* | *100.0* | *48.0* | *83.8* | *73.6* | *89.11%* | *0.1451* | *—* |
| *OneJev-4B (ref #1 pub Accuracy)* | 4.0B | *72.53* | *—* | *79.7* | *100.0* | *43.6* | *71.2* | *68.1* | *89.22%* | *0.1454* | *—* |
| **PieDecision Tiny (0.8B) v1.1 (`T_cal`)** | **0.8B** | **71.60** | **72.55** | 82.8 | **100.0** | 37.0 | 72.9 | 65.3 | 82.35% | 0.2596 | 0.5440 |
| *OpenThai-SystemOne (ref 0.75B peer)* | 0.75B | *64.19* | *62.11* | *76.9* | *70.8* | *39.7* | *61.3* | *72.2* | *82.43%* | *0.2611* | *0.5045* |

- **v1.2 (`b2-v1`) Breakthrough Highlights:**
  - **#1 of all 22 open-weight System One models in Gold Accuracy (`89.63%`)**: `Noul 98.74%` (`Brier 0.0238`), `Choice 89.69%` (`Brier 0.1460`), `Score 45.38%` (`+4.20 pts` over v1.1 `41.18%`).
  - **#1 of all 22 models in Calibration / Brier (`0.1424`, `Log-Loss 0.2734`)**, beating both `Jebadiah 9B v2` (`0.1451`) and `OneJev-4B` (`0.1454`).
  - **#1 among all 4B models & #2 of 22 overall in Coherence (`81.40` `mini` / `81.64` `240`)**, ranking **#1 of 22** on `REP` (`87.8`), `MEA` (`63.2`, **`+10.0 pts`** over v1.1 and **`+10.7 pts`** over #2 on the entire leaderboard), and `LOG` (`87.9`).
  - **Metamorphic relation leaps (`jevbench-240`, `T=1.0`, v1.1 → v1.2):** `negation_wrapper` `0.4% → 43.8%`, `compound_negation` `2.1% → 47.1%`, `choice_complement` `1.3% → >55.8%`, `score_complement` `5.4% → 22.1%`, `score_cumulative` `0.0% → 10.4%`.
  - **Why `T = 1.0` beats per-type `T`:** `B2` coupled-pair + EMD training produces naturally calibrated logits (`T_score = 1.0054`, `T_choice = 0.9627` on `cal_fit_ext`). Keeping uniform `T = 1.0` across all question types preserves exact Kolmogorov probability consistency between Choice/Score and their indicator/cumulative Noul transformations.

---

## 3. External Frontier Benchmark — TypeSafe EvalSafe Customer Service (`N = 3,287`)

Evaluated zero-shot on all **3,287** workflow decision questions of [`typesafeAI/evalsafe-customer-service`](https://huggingface.co/datasets/typesafeAI/evalsafe-customer-service) on Modal NVIDIA L4 (merged BF16, vLLM prefix caching), directly against the 9 frontier models published in `data/run_results.parquet` (Consensus Reference):

| Model | Provider / Class | Consensus Agree | Noul | Choice | Score | Brier vs Ref | TV vs Ref | Cost / 1k Q |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| *`openai/gpt-5.6-sol`* | Frontier API | *94.33%* | *97.04%* | *91.70%* | *87.60%* | *0.0417* | *0.0716* | *$2.0594* |
| *`deepseek-v4-flash`* | Frontier API | *93.30%* | *96.29%* | *91.98%* | *83.69%* | *0.0621* | *0.0896* | *$0.1820* |
| *`anthropic/claude-opus-5`* | Frontier API | *92.91%* | *95.98%* | *90.98%* | *83.90%* | *0.0319* | *0.0732* | *$3.6404* |
| *`typesafe/jev-1.13.0`* | Proprietary System One | *92.64%* | *96.65%* | *89.19%* | *81.93%* | *0.0443* | *0.0879* | *$0.0068* |
| *`deepseek-v4-pro`* | Frontier API | *92.56%* | *96.44%* | *89.47%* | *81.90%* | *0.0500* | *0.0789* | *$1.4669* |
| *`openai/gpt-5.6-terra`* | Frontier API | *91.97%* | *95.34%* | *88.11%* | *84.36%* | *0.0658* | *0.0881* | *$0.7161* |
| *`anthropic/claude-sonnet-5`* | Frontier API | *91.87%* | *95.37%* | *89.84%* | *81.27%* | *0.0499* | *0.0984* | *$1.6622* |
| *`openai/gpt-5.6-luna`* | Frontier API | *91.69%* | *95.74%* | *89.68%* | *78.97%* | *0.0599* | *0.0863* | *$0.0848* |
| *`anthropic/claude-haiku-4-5`* | Frontier Small API | *86.84%* | *92.94%* | *78.99%* | *74.05%* | *0.1111* | *0.1288* | *$0.4664* |
| **PieDecision Standard (4B) v1.2 (`T=1.0`)** 🏆 | **Open-Weight 4B (L4)** | **86.25%** | **93.18%** | **81.48%** | **66.67%** | **0.0986** | **0.1275** | **`$0.0556`** *(incl. L4 cold start)* |
| *PieDecision Standard (4B) v1.1 (`T=1.0`)* | Open-Weight 4B (L4) | 84.67% | 93.33% | 79.51% | 59.08% | 0.1162 | 0.1397 | `$0.0529` |
| **PieDecision 2 2B (`letoan9319/PieDecision-2-2B`, `T=1.0`)** | **Open-Weight 2B Pointer (L4)** | **81.29%** | **91.77%** | **75.44%** | **49.81%** | **0.1658** | **—** | **`~$0.019`** *(L4 steady-state)* |

- **EvalSafe Key Findings:**
  - **v1.1 → v1.2 Leap:** `+7.59 pts` on real customer-service `Score` (`59.08% → 66.67%`), `+1.97 pts` on `Choice` (`79.51% → 81.48%`), `+1.58 pts` overall (`84.67% → 86.25%`), `-15.1%` Brier error (`0.1162 → 0.0986`). Against the Anthropic reference alone, Standard 4B v1.2 reaches **`87.85%`** (`Score 70.49%`, `Brier 0.0785`).
  - **Beats `Claude Haiku 4.5` on `Noul` (`93.18%` vs `92.94%`), `Choice` (`81.48%` vs `78.99%`, `+2.49 pts`), `Brier` (`0.0986` vs `0.1111`), and `TV` (`0.1275` vs `0.1288`)** at **8.4× lower cost** (`$0.0556` vs `$0.4664 / 1k q`, and `~$0.018–0.030 / 1k q` steady-state without L4 cold start — 37× cheaper than `GPT-5.6-sol` and 65× cheaper than `Claude Opus 5`).

---

## 4. Historical Locked Holdout Results (`v1/test_locked` — 2,400 samples, v1.1 Baseline)

*Preserved verbatim from the single-shot v1.1 evaluation (`N = 2,400`, 1,743 `group_id`s, 50% VI / 50% EN):*

| Mode | `six_cell_nll` (Raw → `T_cal`) | Choice All (VI / EN) | Noul Brier | Score MAE (`within-1`) | Choice ECE | `valid_mass` | `flip_rate` (Choice / All) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Standard (`4B`, v1.1)** | `0.1269 →` **`0.1094`** | `89.75%` (`82.17% / 97.33%`) | `0.0085` | **`0.0232`** (`100%`) | `0.0366` | `0.9993` | `5.33% / 2.71%` |
| **Tiny (`0.8B`, v1.1)** | `0.1586 →` `0.1560` | `80.25%` (`81.17% / 79.33%`) | `0.0202` | `0.0337` (`100%`) | `0.1317` | `0.9957` | `5.58% / 3.54%` |
| **Auto Cascade (`Tiny → 4B`, v1.1)** | **`0.1076`** | **`95.25%`** (`93.50% / 97.00%`) | **`0.0061`** | `0.0337` (`100%`) | **`0.0322`** | `0.9970` | 82.9% Tiny / 17.1% 4B |

- **v1.2 Bilingual Dev Parity Check (`v1/dev`, `N=1,200` + `v1_2/dev_ext`, `N=400`):** Standard 4B v1.2 retains `95.83%` bilingual Choice accuracy on `v1/dev` (`VI 96.00% / EN 95.67%`, `Score MAE 0.0466`, `valid_mass 0.9991`) while reaching `67.67%` exact Score accuracy (`70.75%` overall) on held-out natural-language `v1_2/dev_ext`, and achieves `96.67%` Choice coverage / `100.0%` Score coverage on `v1_2/policy` under Wilson 95% UB ≤ 5.0%.

---

## 5. Deployment Hardware Benchmark — NVIDIA L4 (24 GB VRAM, Modal `$0.000329/s` all-in)

Benchmarked on merged BF16 safetensors via vLLM `v0.36.0` (`Qwen3_5ForCausalLM`, `enable_prefix_caching=True`, 20 warm-up requests):

| Tier | Prompt Length | Batch | `p50` (ms) | `p95` (ms) | Throughput (dec/s) | Steady-State USD / 1k decisions |
|---|---:|---:|---:|---:|---:|---:|
| **Standard 4B** | 148 tok | 1 | `76.9` | `554.7`* | `5.10` | `$0.0646` |
| **Standard 4B** | 148 tok | 16 | `454.6` | `469.0` | `35.08` | `$0.0094` |
| **Standard 4B** | 517 tok | 1 | `111.8` | `114.7` | `8.95` | `$0.0368` |
| **Standard 4B** | 517 tok | 16 | `1,486.1` | `1,495.4` | `10.83` | `$0.0304` |
| **Standard 4B** | 2,002 tok | 16 | `895.0` | `895.2` | `18.02` | `$0.0183` |
| **Tiny 0.8B** | 148 tok | 16 | `140.6` | `142.2` | **`113.70`** | **`$0.0029`** |
| **Tiny 0.8B** | 517 tok | 1 | `60.7` | **`63.1`** | `16.46` | `$0.0200` |
| **Tiny 0.8B** | 517 tok | 16 | `326.1` | `327.9` | **`49.09`** | **`$0.0067`** |

*\*First `148-tok batch=1` repeat includes one-time Triton JIT shape compilation; steady-state `p50` is `76.9 ms` (4B) and `60.4 ms` (0.8B).*

---

## 6. Known Limitations & Next Steps

1. **Remaining OOD `Score` Headroom & `CHO` Axis:** While v1.2 lifted `Score` by `+4.20 pts` on JevBench (`45.4%`) and `+7.59 pts` on EvalSafe (`66.7%`) and pushed `MEA` to `#1` (`63.2`), JevBench `CHO` (`68.1` `mini` / `71.4` `240`) and long-context multi-policy `Score` (`66.7%` vs `79–88%` for frontier 30B–frontier APIs) remain the primary headroom for a future v1.3 / 9B tier.
2. **Tiny (0.8B) Upgrade Pending:** `Tiny (0.8B)` currently remains on `v1.1` (`b1-v1`) pending rollout of the `v1_2` `b2-v1` recipe to `qwen35_0_8b`.
3. **Training Padding Invariant:** Hybrid `Qwen3.5` training (`jobs/train.py`) uses **right-padding + last-real-token gather** (`_forward_last_real_logits`) rather than left-padding to prevent all-masked FlashAttention/SDPA query tiles (`pad_count >= 128`) from producing `NaN` `dQ` gradients on mixed short/long batches.
4. **Observe-Only Rollout Recommended First:** Keep `observe_only=True` during initial production shadow deployment to verify domain-specific calibration before enabling automated actions.
5. **Strict Context Limit:** Inputs exceeding `2,048` prompt tokens are rejected deterministically with `PROMPT_TOO_LONG` (HTTP `422`) rather than silently truncated.
