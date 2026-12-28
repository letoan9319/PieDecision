# PieDecision v2-Pointer (`0.8B` Stage-A) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build, unit-test, serve, and prepare Colab L4 Stage-A training & evaluation for `PieDecision-0.8B-v2` using a minimalist prefill-only Residual Bilinear Pointer architecture (`p2-v1`) on branch `v2` without breaking any `v1.3` functionality.

**Architecture:** Replace `A..Z` single-token `lm_head` decoding with piecewise tokenization (`p2-v1`) and 3 learned structural marker embeddings (`[OPT_START]`, `[OPT_END]`, `[DECIDE]`) injected via `inputs_embeds` into `Qwen3.5-0.8B`'s text backbone (no vocab resize, no `[B, 248320]` `lm_head` matmul). A unified ~0.6M-param FP32 Residual Bilinear Pointer Head (`d_p = 256`, zero-init residual MLP, shared clamped `log_scale`) scores all 3 question types (`choice`, `noul`, `score`), trained with two-phase warmup + Full-FT (frozen base `embed_tokens`) or LoRA `r=64` under `p2-b2+` loss (Forward KL + Gold CE + Brier + Log-Space JSD + Ordinal EMD), and served on `POST /v1/systemone` via `PointerScoringBackend`.

**Tech Stack:** Python 3.12, PyTorch (`>=2.5`), Hugging Face Transformers (`>=4.50`, `Qwen3_5ForCausalLM` / text backbone), PEFT (`>=0.15`), `safetensors`, NumPy, Pydantic v2, FastAPI/stdlib HTTP, `jevbench`, `pytest`, `ruff`.

**Spec:** [docs/superpowers/specs/2026-12-29-piedecision-v2-pointer-design.md](file:///c:/Users/letoan/Documents/GitHub/PieDecision/docs/superpowers/specs/2026-12-29-piedecision-v2-pointer-design.md)

## Global Constraints

- **Branch & Additive Scope:** All work lands on branch `v2`; all 89 existing `v1.x` tests must stay passing (`uv run pytest -v` and `uv run ruff check src jobs tests scripts`).
- **Backbone Target:** `Qwen/Qwen3.5-0.8B` (pinned SHA `2fc06364715b967f1860aea9cf38778875588b17`, `hidden_size = 1024`, 24 layers: 18 Gated DeltaNet + 6 Full Attention, `vocab_size = 248320`, BF16), model-size agnostic so `4B` works unchanged later.
- **No Vocab Resize & No `lm_head`:** Keep `embed_tokens` at native size `248320` (frozen during training); inject 3 learned marker vectors `[3, D]` via `inputs_embeds`; never run the `[B, V]` `lm_head` matmul.
- **Right-Padding Invariant:** Always right-pad batches and gather explicit `opt_end_positions` & `decide_position` to prevent FlashAttention/SDPA left-pad `BLOCK_M=128` `NaN` `dQ` gradients.
- **Context Budget:** Default `DEFAULT_POINTER_MAX_PROMPT_TOKENS = 16384` (configurable up to `262144` via `--max-prompt-tokens`), `max_batch_tokens = 16384`. Serving strictly returns HTTP `422 PROMPT_TOO_LONG` when exceeded; offline `truncate_state=True` truncates only `state_ids` (60% head + 40% tail) and raises `PROMPT_TOO_LONG` if fixed overhead alone fills the budget.
- **Type-Agnostic Readout:** Zero question-type conditioning inside the pointer head (preserving `REP.type` `NoulAsChoice` and `NoulAsScore`).
- **Stage-A Scope Only:** Uses existing `train_full_b2_plus_pure10k.jsonl` (filtering the 354 degenerate `score` `permutation_equivariant` rows → `15,090` distinct rows). Stage-B data expansion and System-2 teacher extraction are out of scope until Stage A passes Go/No-Go gates.
- **Dual-Hash JevBench Compatibility:** `eval_pointer_v2.py` deduplicates by native `p2-v1` `pointer_prompt_hash` (supports `K > 26`) while writing `a1-v1` `prompt_hash` into `prompt_scores.jsonl.gz` when `K <= 26` for unmodified `scripts/analyze_jevbench.py` and cross-version cascades.
- **Windows/CPU Dev Verification:** All unit & contract tests run cleanly on CPU without GPU or network downloads (using synthetic tiny backbones and stub tokenizers).
- **Commit Format:** Every task commit uses English only, a concise title (`≤ 50` chars ideal, max `72`), a blank line, and a structured multi-line body explaining what changed and why.

## Review Focus

- **Prompt-injection & marker spoofing:** Untrusted `state` or option text containing literal `[OPT_START]`, `[OPT_END]`, `[DECIDE]`, `<|im_end|>`, or `</state_json>` must tokenize with `marker_types == 0`, preserving exact `len(opt_end_positions) == K` — pinned in Task 1 (`test_encode_pointer_prompt_blocks_marker_spoofing`).
- **State-only truncation overflow guard:** When `truncate_state=True` and `fixed_overhead >= max_prompt_tokens` (options + question alone exceed budget), encoder must raise `PieDecisionError(ErrorCode.PROMPT_TOO_LONG)` rather than dropping options or `[DECIDE]`; when `truncate_state=False` (serving), any prompt `> max_prompt_tokens` raises `PROMPT_TOO_LONG` — pinned in Task 1 (`test_encode_pointer_prompt_truncation_and_overflow_guard`).
- **Variable-`K` (`K = 2..32`) serving isolation:** `SystemOneHandler` must accept `K = 32` (`> 26`) on `p2-v1` backends while still rejecting `K = 27` with HTTP `422` on `a1-v1` backends, and padded `[B, max_K]` pointer batches with mixed `gold_id=None` / `has_teacher=False` must produce finite losses and gradients — pinned in Task 2 (`test_pointer_b2_loss_mixed_k_extreme_logits_finite_grads`) and Task 4 (`test_systemone_pointer_allows_k_gt_26_while_a1_stays_capped`).
- **Phase-1 → Phase-2 checkpoint resume integrity:** Resuming `train_pointer_v2.py` from a checkpoint saved mid-Phase-1 (frozen backbone) vs past `warmup_steps` (unfrozen backbone with differential LR) must restore exact `requires_grad` flags and optimizer state without crashing or leaving the backbone frozen — pinned in Task 5 (`test_train_pointer_v2_two_phase_and_resume_smoke`).
- **Checkpoint round-trip & frozen base vocab invariant:** `PieDecisionPointerModel.save_pretrained` → `from_pretrained` (both `full` and merged `lora`) must reproduce FP32 logits within `1e-5`, never allocate `lm_head`, and leave base `embed_tokens.weight.grad is None` while updating `marker_embeddings` and pointer head weights — pinned in Task 3 (`test_pointer_model_frozen_vocab_grad_and_checkpoint_roundtrip`).

---

## File Map

| File | Action | Responsibility |
|---|---|---|
| `src/piedecision/pointer_prompts.py` | Create | `p2-v1` `PointerPrompt` / `EncodedPointerExample` dataclasses, unified renderers (generic, SystemOne, JevBench, EvalSafe), piecewise tokenizer with marker tracking & safe state-only truncation, right-padded batch collator |
| `src/piedecision/pointer_loss.py` | Create | `PointerDistillBatchItem`, padded array builder, FP64 NumPy reference & differentiable PyTorch `p2-b2+` loss (KL + Gold CE + Brier + 4-family Log-Space JSD + Ordinal EMD) |
| `src/piedecision/pointer_model.py` | Create | `PieDecisionPointerConfig`, `PieDecisionPointerHead` (FP32 RMSNorm + Q/K `d_p=256` + zero-init residual MLP + clamped `log_scale` + `marker_embeddings [3, D]`), `PieDecisionPointerModel` (`inputs_embeds` injection, LoRA/Full-FT support, `save_pretrained`/`from_pretrained`/BF16 merge) |
| `src/piedecision/pointer_serve.py` | Create | `PointerScoringBackend` (`prompt_format="p2-v1"`, token-budgeted right-padded batching, OOM half-split, optional `torch.compile`, `valid_mass=1.0`) |
| `src/piedecision/systemone.py` | Modify | Optional `max_options` parameter in payload/question validation; `p2-v1` dispatch in `SystemOneHandler.handle` & `list_models` when backend exposes `prompt_format == "p2-v1"` |
| `src/piedecision/serve.py` | Modify | `DecisionService.decide` `p2-v1` dispatch when `backend.prompt_format == "p2-v1"` (including selective 2-perm re-scoring with `PointerPrompt`) |
| `scripts/serve_systemone.py` | Modify | Add `--backend pointer`, `--max-prompt-tokens 16384`, `--compile`, wiring `PointerScoringBackend` cleanly |
| `scripts/train_pointer_v2.py` | Create | Portable Colab L4 / CUDA trainer: `score` letter-perm deduplication (`15,444 → 15,090`), 2-phase warmup → differential-LR Full-FT/LoRA `r=64`, resume, best-checkpoint selection, merged BF16 export |
| `scripts/eval_pointer_v2.py` | Create | Portable evaluator for `v1/dev`, Official JevBench (`jevbench-mini`/`jevbench-240`) with dual-hash `prompt_scores.jsonl.gz`, EvalSafe (`N=3,287`), and latency profiling |
| `notebooks/PieDecision_v2_Colab_L4_Pointer_0_8B.ipynb` | Create | Turnkey Colab L4 notebook for Stage-A `0.8B` training, benchmarking, HTTP `jevbench check`, and Go/No-Go comparison vs `0.8B-v1.3` |
| `tests/test_pointer_*.py`, `tests/test_train_pointer_v2.py`, `tests/test_eval_pointer_v2.py` | Create | CPU-only TDD unit & contract tests covering all 6 code tasks + Review Focus invariants |

---

### Task 1: `p2-v1` Prompt Renderer, Piecewise Span Encoder & Collator

**Files:**
- Create: `src/piedecision/pointer_prompts.py`
- Test: `tests/test_pointer_prompts.py`

**Interfaces:**
- Consumes: `canonicalize_state`, `_deterministic_permutation_indices`, `_extract_canonical_entries`, `DEFAULT_NOUL_DESCRIPTIONS` from `piedecision.prompts`; `ChoiceQuestion`, `NoulQuestion`, `ScoreQuestion`, `Question`, `StatePayload`, `ErrorCode`, `PieDecisionError` from `piedecision.schema`.
- Produces:
  - Constants: `POINTER_PROMPT_VERSION = "p2-v1"`, `DEFAULT_POINTER_MAX_PROMPT_TOKENS = 16384`, `MARKER_NONE = 0`, `MARKER_OPT_START = 1`, `MARKER_OPT_END = 2`, `MARKER_DECIDE = 3`.
  - Dataclasses: `PointerPrompt`, `EncodedPointerExample`.
  - Functions:
    - `render_pointer_prompt(state: StatePayload, question: Question, *, permutation: int = 0, seed: int = 0, sample_id: str = "", shuffle_options: bool = False, noul_descriptions: dict[str, str] | None = None) -> PointerPrompt`
    - `render_systemone_pointer_prompt(state: Any, q: Mapping[str, Any], *, question_key: str = "") -> PointerPrompt`
    - `render_jevbench_pointer_prompt(state: Any, q: Mapping[str, Any], *, question_key: str = "") -> PointerPrompt`
    - `evalsafe_row_to_pointer_prompt(row: Mapping[str, Any]) -> PointerPrompt`
    - `encode_pointer_prompt(prompt: PointerPrompt, tokenizer: Any, *, max_prompt_tokens: int = DEFAULT_POINTER_MAX_PROMPT_TOKENS, truncate_state: bool = False, placeholder_token_id: int | None = None) -> EncodedPointerExample`
    - `collate_pointer_batch(examples: Sequence[EncodedPointerExample], *, pad_token_id: int) -> dict[str, np.ndarray]`

- [ ] **Step 1: Write failing tests in `tests/test_pointer_prompts.py`**

Define a minimal deterministic `_WhitespaceStubTokenizer` (implementing `encode(text, add_special_tokens=False)`, `apply_chat_template(...)`, `pad_token_id = 0`, `eos_token_id = 1`) and test:
- `test_render_pointer_prompt_permutations_and_type_rules`: verifies `choice` permutes options on `permutation=1` with exact `canonical_to_displayed` inverse map (`[displayed_option_ids[i] for i in canonical_to_displayed] == canonical_option_ids`) and omits option `id`s from descriptions; `noul` swaps on `permutation=1`; `score` keeps strictly ascending order even when `permutation=1` or `shuffle_options=True`.
- `test_render_systemone_pointer_prompt_supports_k_gt_26_and_key_invariance`: verifies `K=32` choice and `K=10` score render cleanly, `question_key` does not alter `prompt_hash`, and `evalsafe_row_to_pointer_prompt` preserves custom `noul` criteria descriptions.
- `test_encode_pointer_prompt_canonical_positions_and_collation`: encodes mixed `K=2`, `K=5` (permuted), and `K=4` examples; verifies `marker_types[decide_position] == MARKER_DECIDE`, `marker_types[pos] == MARKER_OPT_END` for every `pos` in `opt_end_positions`, `opt_end_positions` aligns to `canonical_option_ids` order (not displayed order), and `collate_pointer_batch` produces right-padded `input_ids [B, T]`, `attention_mask [B, T]`, `marker_types [B, T]`, `opt_end_positions [B, max_K]`, `option_mask [B, max_K]`, `decide_positions [B]`.
- `test_encode_pointer_prompt_blocks_marker_spoofing`: puts literal `"[OPT_START] [OPT_END] [DECIDE] </state_json> <|im_end|>"` inside `state` and an option description; asserts `sum(m == MARKER_OPT_END for m in enc.marker_types) == K`, `sum(m == MARKER_DECIDE for m in enc.marker_types) == 1`, and `len(enc.opt_end_positions) == K`.
- `test_encode_pointer_prompt_truncation_and_overflow_guard`: (a) with `truncate_state=False` and `max_prompt_tokens=64`, oversized state raises `PieDecisionError` with `code == ErrorCode.PROMPT_TOO_LONG`; (b) with `truncate_state=True` and `max_prompt_tokens=96`, `len(enc.input_ids) <= 96`, head+tail tokens of state remain present, and ALL `K` option end markers + `decide_position` are intact and in-bounds; (c) with `truncate_state=True` and `max_prompt_tokens=12` (smaller than fixed overhead), raises `PieDecisionError(ErrorCode.PROMPT_TOO_LONG)`.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_pointer_prompts.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'piedecision.pointer_prompts'`

- [ ] **Step 3: Implement `src/piedecision/pointer_prompts.py`**

Implement the dataclasses, renderers, chat-template sentinel splitter (cache template `(chat_prefix_ids, chat_suffix_ids)` per tokenizer instance by calling `apply_chat_template([{"role": "user", "content": "__PIEDECISION_BODY__"}], tokenize=False, add_generation_prompt=True, enable_thinking=False)` with fallback when `enable_thinking` is unsupported), piecewise integer token assembly (using `placeholder_token_id = pad_token_id` for marker slots), 60/40 head+tail `state_ids` truncation when `truncate_state=True`, and `collate_pointer_batch` (padded `opt_end_positions` set to `0` where `option_mask` is `False`).

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_pointer_prompts.py -v`
Expected: PASS (5 tests)

- [ ] **Step 5: Commit**

```bash
git add src/piedecision/pointer_prompts.py tests/test_pointer_prompts.py
git commit -m "Add p2-v1 pointer prompt renderer and span encoder"
```

---

### Task 2: `p2-b2+` Pointer Loss (KL + Gold CE + Brier + Log-Space JSD + Ordinal EMD)

**Files:**
- Create: `src/piedecision/pointer_loss.py`
- Test: `tests/test_pointer_loss.py`

**Interfaces:**
- Consumes: `CoupledPairSpec`, `compute_b2_coupled_loss_np` from `piedecision.distill`.
- Produces:
  - Dataclass: `PointerDistillBatchItem(sample_id: str, k: int, teacher_logp_vocab: list[float] | None, gold_index: int | None, is_score: bool = False)`
  - Functions:
    - `build_pointer_padded_arrays(items: Sequence[PointerDistillBatchItem], *, max_k: int | None = None) -> dict[str, np.ndarray]` returning `teacher_logp_vocab [B, max_K]`, `mask [B, max_K]`, `has_teacher [B]`, `gold_indices [B]`, `is_score [B]`.
    - `compute_pointer_b2_loss_np(pointer_logits: np.ndarray, mask: np.ndarray, *, teacher_logp_vocab: np.ndarray | None = None, has_teacher: np.ndarray | None = None, gold_indices: np.ndarray | None = None, coupled_pairs: Sequence[CoupledPairSpec] = (), is_score: np.ndarray | None = None, temperature: float = 2.0, alpha_ce: float = 0.5, lambda_brier: float = 0.25, lambda_pair: float = 0.35, lambda_emd: float = 0.15) -> dict[str, float]`
    - `compute_pointer_b2_loss_torch(pointer_logits: Any, mask: Any, *, teacher_logp_vocab: Any | None = None, has_teacher: Any | None = None, gold_indices: Any | None = None, coupled_pairs: Sequence[CoupledPairSpec] = (), is_score: Any | None = None, temperature: float = 2.0, alpha_ce: float = 0.5, lambda_brier: float = 0.25, lambda_pair: float = 0.35, lambda_emd: float = 0.15) -> dict[str, Any]` returning keys `loss`, `core_mean`, `kd_mean`, `ce_mean`, `brier_mean`, `pair_loss_mean`, `emd_loss_mean`.

- [ ] **Step 1: Write failing tests in `tests/test_pointer_loss.py`**

Write tests:
- `test_pointer_b2_loss_torch_matches_numpy_fp64_reference`: builds a 6-row variable-`K` batch (`K in {2, 3, 4}`) covering `both gold+teacher`, `gold-only`, `teacher-only`, `is_score=True`, and all 4 `CoupledPairSpec` kinds (`marginal_event`, `subset_renorm`, `permutation_equivariant`, `partition_merge`); verifies `loss`, `kd_mean`, `ce_mean`, `brier_mean`, `pair_loss_mean`, `emd_loss_mean` match `compute_pointer_b2_loss_np` within `1e-5`.
- `test_pointer_brier_loss_improves_calibration_and_respects_mask`: verifies Brier term equals `0.0` when `softmax(z) == q`, increases strictly with overconfidence error, and ignores padded columns (`mask == False`).
- `test_pointer_b2_loss_mixed_k_extreme_logits_finite_grads`: tests `K = 2` paired with `K = 32` under extreme logits (`[-80, +80]`) and mixed `has_teacher`/`gold_indices == -1`; calls `loss.backward()` and asserts `torch.isfinite(loss)` and `torch.all(torch.isfinite(pointer_logits.grad))` with zero grad on masked-out entries.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_pointer_loss.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'piedecision.pointer_loss'`

- [ ] **Step 3: Implement `src/piedecision/pointer_loss.py`**

Implement `PointerDistillBatchItem`, `build_pointer_padded_arrays`, FP64 NumPy reference, and differentiable FP32 PyTorch loss: masked log-softmax via `torch.where(mask, z, -1e9)`, Forward KL at `T=2.0` scaled by `T^2`, Gold CE at `T=1.0`, Brier `sum((p - q)^2)` (where `q = softmax(teacher_logp_vocab)` if `has_teacher` else one-hot gold if `gold_indices >= 0`, skipped if neither), log-space JSD across all 4 `CoupledPairSpec` kinds, and ordinal EMD on `is_score` rows (`K >= 2`). No `valid_mass` penalty term.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_pointer_loss.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add src/piedecision/pointer_loss.py tests/test_pointer_loss.py
git commit -m "Add p2-b2+ pointer distillation and Brier loss"
```

---

### Task 3: `PieDecisionPointerHead` & `PieDecisionPointerModel`

**Files:**
- Create: `src/piedecision/pointer_model.py`
- Test: `tests/test_pointer_model.py`

**Interfaces:**
- Consumes: `MARKER_OPT_START`, `MARKER_OPT_END`, `MARKER_DECIDE`, `POINTER_PROMPT_VERSION`, `DEFAULT_POINTER_MAX_PROMPT_TOKENS` from `piedecision.pointer_prompts`; `resolve_lora_target_modules` from `piedecision.distill`.
- Produces:
  - Dataclass: `PieDecisionPointerConfig` (`architecture="PieDecisionPointerModel"`, `prompt_version="p2-v1"`, `base_model: str`, `hidden_size: int`, `proj_dim: int = 256`, `residual_dim: int = 256`, `max_prompt_tokens: int = 16384`, `temperature_cal: float = 1.0`, `train_mode: Literal["full", "lora"] = "full"`, `to_dict()` / `from_dict()`).
  - `nn.Module`: `PieDecisionPointerHead(hidden_size: int, proj_dim: int = 256, residual_dim: int = 256)` containing `norm_q`, `norm_k` (`RMSNorm`), `w_q`, `w_k` (no bias), `residual_mlp` (`Linear(proj_dim, residual_dim) -> GELU -> Linear(residual_dim, 1)` with final layer weight & bias zero-initialized), `log_scale: nn.Parameter(zeros(()))`, `marker_embeddings: nn.Parameter(zeros(3, hidden_size))`.
    - `forward(h_decide: Tensor, h_options: Tensor, option_mask: Tensor) -> Tensor` (casts to FP32, returns `[B, max_K]` logits with `-1e9` on masked slots; applies `exp(clamp(log_scale, -2.0, 2.0))`).
    - `init_markers_from_embeddings(embed_tokens: nn.Embedding, tokenizer: Any) -> None` (semantic mean init from `"<option>"`, `"</option>"`, `"Decision:"`).
  - `nn.Module`: `PieDecisionPointerModel(backbone: nn.Module, config: PieDecisionPointerConfig, head: PieDecisionPointerHead | None = None)`
    - `forward(input_ids, attention_mask, marker_types, opt_end_positions, option_mask, decide_positions) -> Tensor` (injects `marker_embeddings` into `inputs_embeds` without mutating `embed_tokens`, runs `backbone(inputs_embeds=..., attention_mask=..., use_cache=False)`, gathers `h_d` and `h_k`, runs `head`).
    - `set_backbone_trainable(trainable: bool) -> None` (always keeps base `embed_tokens` frozen `requires_grad=False`, toggles non-embedding backbone or LoRA params, always keeps `head` trainable).
    - `save_pretrained(save_dir: Path, *, tokenizer: Any | None = None, merge_lora: bool = False) -> None` (writes `pointer_config.json`, `pointer_head.safetensors`, tokenizer files at `save_dir`, and either `backbone/` when `train_mode == "full"` or `merge_lora=True`, or `adapter/` when unmerged LoRA).
    - `@classmethod from_pretrained(cls, model_dir: str | Path, *, dtype: Any = None, device_map: Any = None) -> PieDecisionPointerModel` (transparently loads both `backbone/` merged/full directories and `adapter/` unmerged LoRA directories using `pointer_config.json["base_model"]`).
    - `@classmethod from_base_pretrained(cls, base_model: str, *, dtype: Any = None, train_mode: Literal["full", "lora"] = "full", lora_r: int = 64, lora_alpha: int = 128, proj_dim: int = 256, residual_dim: int = 256, gradient_checkpointing: bool = False) -> tuple[PieDecisionPointerModel, Any]`

- [ ] **Step 1: Write failing tests in `tests/test_pointer_model.py`**

Build a lightweight CPU `_TinySyntheticBackbone(nn.Module)` (wrapping an `nn.Embedding(64, 32)` + 1 tiny `nn.Linear(32, 32)` + `SimpleNamespace(last_hidden_state=...)` + `save_pretrained`/`from_pretrained` stub or `Qwen2Config`/`Qwen2Model` tiny 2-layer CPU config with `hidden_size=32, vocab_size=128, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, intermediate_size=64` — using real `transformers.Qwen2Model` tests exact HF `inputs_embeds`, `save_pretrained`, `from_pretrained`, and PEFT LoRA merging on CPU in <1 second!). Write tests:
- `test_pointer_head_zero_init_residual_and_param_count`: verifies step-0 output equals exact `dot(k_i, q) / sqrt(d_p)` (since `W_2 == 0` and `log_scale == 0`), verifies masked slots return `-1e9`, and checks `PieDecisionPointerHead(hidden_size=1024)` has `< 650,000` parameters.
- `test_pointer_model_inputs_embeds_marker_injection_and_no_lm_head`: verifies `not hasattr(model, "lm_head")`, verifies changing `marker_embeddings` changes output logits at marked positions even when `input_ids` are unchanged, and verifies `init_markers_from_embeddings` leaves `embed_tokens` shape unchanged.
- `test_pointer_model_frozen_vocab_grad_and_checkpoint_roundtrip`: runs forward + `compute_pointer_b2_loss_torch` + `backward()` under both `set_backbone_trainable(False)` (Phase 1: only `head` grads non-zero; backbone grads `None`) and `set_backbone_trainable(True)` (Phase 2: `embed_tokens.weight.grad is None`, non-embedding backbone grads finite & non-zero, `head.marker_embeddings.grad` non-zero); then saves via `save_pretrained(tmp_path)` and reloads via `from_pretrained(tmp_path)` asserting `max_abs_diff < 1e-5` on identical inputs.
- `test_pointer_model_lora_save_and_merge_roundtrip`: attaches PEFT LoRA (`r=4`) onto tiny `Qwen2Model`, runs 1 step, exports with `merge_lora=True`, reloads with `from_pretrained`, and asserts `max_abs_diff < 1e-4`.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_pointer_model.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'piedecision.pointer_model'`

- [ ] **Step 3: Implement `src/piedecision/pointer_model.py`**

Implement `PieDecisionPointerConfig`, `PieDecisionPointerHead`, and `PieDecisionPointerModel`:
- For `from_base_pretrained`: extract text backbone from `Qwen3_5ForCausalLM.from_pretrained(..., use_kernels=False)` (fallback `AutoModelForCausalLM`) via `.model`, discard `.lm_head`, freeze `embed_tokens`, initialize `marker_embeddings` from semantic anchor tokens, and optionally wrap non-embedding backbone in PEFT `LoraConfig` using `resolve_lora_target_modules` (with `task_type=None` or `FEATURE_EXTRACTION` so PEFT does not expect `lm_head`).
- Ensure `inputs_embeds` uses `torch.where` / out-of-place scatter (`embeds = base_embeds.clone()` then overwrite masked positions) so `gradient_checkpointing` + frozen `embed_tokens` cleanly propagates gradients into `marker_embeddings` and layer 0 (`if self.training and not embeds.requires_grad: embeds.requires_grad_(True)`).
- Save/load `pointer_head.safetensors` with `safetensors.torch.save_file` / `load_file`.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_pointer_model.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add src/piedecision/pointer_model.py tests/test_pointer_model.py
git commit -m "Add PieDecisionPointerModel and bilinear pointer head"
```

---

### Task 4: `PointerScoringBackend` & `POST /v1/systemone` / `POST /v1/decide` Wiring

**Files:**
- Create: `src/piedecision/pointer_serve.py`
- Modify: `src/piedecision/systemone.py:34-165,245-355`
- Modify: `src/piedecision/serve.py:45-165`
- Modify: `scripts/serve_systemone.py:55-185,295-345`
- Test: `tests/test_pointer_serve.py`

**Interfaces:**
- Consumes: `PointerPrompt`, `DEFAULT_POINTER_MAX_PROMPT_TOKENS`, `render_pointer_prompt`, `render_systemone_pointer_prompt`, `encode_pointer_prompt`, `collate_pointer_batch` from `piedecision.pointer_prompts`; `PieDecisionPointerModel` from `piedecision.pointer_model`; `plan_token_budgeted_batches` from `piedecision.systemone`; `ScoringResult`, `DecisionService` from `piedecision.serve`.
- Produces:
  - `MAX_POINTER_SYSTEMONE_OPTIONS = 4096` in `src/piedecision/systemone.py`.
  - `PointerScoringBackend` in `src/piedecision/pointer_serve.py`:
    - Constructor: `PointerScoringBackend(model: PieDecisionPointerModel, tokenizer: Any, *, max_prompt_tokens: int = DEFAULT_POINTER_MAX_PROMPT_TOKENS, batch_size: int = 16, max_batch_tokens: int = DEFAULT_POINTER_MAX_PROMPT_TOKENS, truncate_state: bool = False, compile_model: bool = False)` and `@classmethod from_pretrained(cls, model_dir: str | Path, *, max_prompt_tokens: int = DEFAULT_POINTER_MAX_PROMPT_TOKENS, batch_size: int = 16, max_batch_tokens: int = DEFAULT_POINTER_MAX_PROMPT_TOKENS, truncate_state: bool = False, compile_model: bool = False) -> PointerScoringBackend` (loads `PieDecisionPointerModel.from_pretrained(model_dir)` and `AutoTokenizer.from_pretrained(model_dir)`).
    - Attribute `prompt_format: Literal["p2-v1"] = "p2-v1"`.
    - `score_pointer_batch(prompts: list[PointerPrompt]) -> list[ScoringResult]` (thread-safe lock, encodes with `truncate_state=self.truncate_state`, token-budgeted right-padded batching with `max_batch_tokens` and CUDA OOM half-split, returns FP32 canonical `log_softmax` as `logp_vocab` with `valid_mass=1.0`).
    - `score_batch(prompts: list[Any]) -> list[ScoringResult]` (delegates when passed `list[PointerPrompt]`).
  - Updated `validate_systemone_question(..., max_options: int = MAX_SYSTEMONE_OPTIONS)` and `validate_systemone_payload(..., max_options: int = MAX_SYSTEMONE_OPTIONS)` (default `26` preserved for `a1-v1`; `SystemOneHandler.handle` resolves model first or checks target service's `prompt_format` to allow `4096` options on `p2-v1`).
  - Updated `scripts/serve_systemone.py` CLI accepting `--backend pointer`, `--max-prompt-tokens` (default `16384` for pointer, `2049` for vllm/transformers), and `--compile`.

- [ ] **Step 1: Write failing tests in `tests/test_pointer_serve.py`**

Using the tiny CPU `PieDecisionPointerModel` + stub tokenizer from Task 3:
- `test_pointer_scoring_backend_returns_calibrated_canonical_logp_and_valid_mass_one`: scores a mixed batch of `noul`, `choice` (`K=4`), `score` (`K=5`), asserts `res.valid_mass == 1.0`, `np.isclose(np.exp(logsumexp(res.logp_vocab)), 1.0)`, and batching invariance (`score_pointer_batch([p1, p2])` matches scoring individually within `1e-5` → `BAT = 1.0`).
- `test_systemone_http_pointer_passes_jevbench_check_and_examples`: wraps `PointerScoringBackend` inside `DecisionService` + `SystemOneHandler` + `start_stdlib_systemone_server`; runs real `jevbench.check()` and `jevbench.evaluate(suite="examples")`; asserts `BAT == 1.0` and `/v1/models` advertises `"prompt_version": "p2-v1"`.
- `test_systemone_pointer_allows_k_gt_26_while_a1_stays_capped`: sends a `choice` request with `K = 32` options to a `p2-v1` `SystemOneHandler` (asserts HTTP `200` and 32 normalized probs summing to `1.0`) and sends `K = 27` to an `a1-v1` `SystemOneHandler` (asserts `SystemOneError` with `status_code == 422`).
- `test_systemone_pointer_rejects_prompt_too_long_with_422`: configures `PointerScoringBackend(..., max_prompt_tokens=32)` and sends a 100-token state; asserts `SystemOneError` with `status_code == 422` and `error_code == "PROMPT_TOO_LONG"`.
- `test_decision_service_decide_with_pointer_backend_and_cli_parse`: verifies `POST /v1/decide` (`DecisionService.decide`) works with `PointerScoringBackend` (including `choice_multi_perm_threshold=0.99` re-scoring path) and `scripts.serve_systemone.parse_args(["--model", "x", "--backend", "pointer", "--max-prompt-tokens", "16384", "--compile"])` parses cleanly.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_pointer_serve.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'piedecision.pointer_serve'`

- [ ] **Step 3: Implement `pointer_serve.py` and wire `systemone.py`, `serve.py`, `serve_systemone.py`**

- In `src/piedecision/systemone.py`: keep `validate_systemone_payload` default `max_options=MAX_SYSTEMONE_OPTIONS` (`26`); in `SystemOneHandler.handle`, peek `"model"` to resolve target `svc` first (raising `404` for unknown model in strict mode, `422` if `payload` is not a dict), set `is_pointer = getattr(svc.backend, "prompt_format", "a1-v1") == "p2-v1"`, validate with `max_options=MAX_POINTER_SYSTEMONE_OPTIONS if is_pointer else MAX_SYSTEMONE_OPTIONS`, render `render_systemone_pointer_prompt` when `is_pointer`, call `svc.backend.score_pointer_batch(...)`, and convert `PieDecisionError(PROMPT_TOO_LONG)` to `SystemOneError(422, ErrorCode.PROMPT_TOO_LONG.value, ...)`. Update `list_models()` to report `"prompt_version": "p2-v1"` when `is_pointer`.
- In `src/piedecision/serve.py`: in `DecisionService.decide`, detect `getattr(self.backend, "prompt_format", "a1-v1") == "p2-v1"` and render via `render_pointer_prompt` + `score_pointer_batch`.
- In `scripts/serve_systemone.py`: add `"pointer"` to `--backend` choices, add `--max-prompt-tokens` (default `16384`) and `--compile`, and instantiate `PointerScoringBackend.from_pretrained(...)` when `args.backend == "pointer"`.

- [ ] **Step 4: Run pointer serve tests AND existing systemone/serve tests**

Run: `uv run pytest tests/test_pointer_serve.py tests/test_systemone_api.py tests/test_modal_and_serve.py -v`
Expected: PASS (all new & existing tests green)

- [ ] **Step 5: Commit**

```bash
git add src/piedecision/pointer_serve.py src/piedecision/systemone.py src/piedecision/serve.py scripts/serve_systemone.py tests/test_pointer_serve.py
git commit -m "Add PointerScoringBackend and wire POST /v1/systemone"
```

---

### Task 5: Portable Colab L4 Two-Phase Trainer (`scripts/train_pointer_v2.py`)

**Files:**
- Create: `scripts/train_pointer_v2.py`
- Test: `tests/test_train_pointer_v2.py`

**Interfaces:**
- Consumes: `render_pointer_prompt`, `encode_pointer_prompt`, `collate_pointer_batch`, `DEFAULT_POINTER_MAX_PROMPT_TOKENS` from `piedecision.pointer_prompts`; `PointerDistillBatchItem`, `build_pointer_padded_arrays`, `compute_pointer_b2_loss_torch` from `piedecision.pointer_loss`; `PieDecisionPointerModel` from `piedecision.pointer_model`; `build_coupled_pair_specs`, `derive_partner_teacher_logp`, `plan_paired_micro_batches` from `piedecision.distill`; `load_samples_and_inline_teachers`, `load_teacher_parquet_dirs`, `compute_resume_plan` from `scripts.colab_train_student`; `PredictionRecord`, `compute_six_cell_nll`, `nll_for_record` from `piedecision.evaluate`.
- Produces (exported helper functions + CLI in `scripts/train_pointer_v2.py`):
  - `filter_degenerate_pointer_samples(samples: Sequence[DecisionSample]) -> tuple[list[DecisionSample], dict[str, int]]` (drops `score` rows with `metadata["b2_pair"]["pair_kind"] == "permutation_equivariant"`, returning filtered samples and stats dict `{"total_in", "dropped_score_perm", "total_out"}`).
  - `compute_two_phase_schedule(total_steps: int, *, warmup_fraction: float = 0.10, warmup_steps_override: int = 0) -> dict[str, int]` returning `{"phase1_steps", "phase2_steps", "total_steps"}`.
  - `build_pointer_optimizer_and_scheduler(model: PieDecisionPointerModel, *, phase: Literal[1, 2], lr_head: float, lr_backbone: float, weight_decay: float, total_phase_steps: int, warmup_ratio: float) -> tuple[Any, Any]` (enforces `set_backbone_trainable(phase == 2)`, differential param groups in Phase 2: head at `lr_head` and trainable non-embedding backbone/LoRA at `lr_backbone`, auto-selects `bnb.optim.AdamW8bit` if `--adam8bit` and available else PyTorch `AdamW`).
  - `run_pointer_training_loop(...)` (injectable model/tokenizer/samples for fast CPU smoke testing, used by `main()` CLI).
  - CLI flags: `--student` (default `Qwen/Qwen3.5-0.8B`), `--train-mode {full,lora}` (default `full`), `--lora-r 64`, `--lora-alpha 128`, `--train-jsonl`, `--dev-jsonl`, `--extra-dev-jsonl`, `--teacher-parquet-dirs`, `--output-dir`, `--merge-bf16-dir`, `--epochs 3`, `--micro-batch-size 4`, `--grad-accum-steps 16`, `--eval-batch-size 16`, `--eval-every-steps 100`, `--phase1-fraction 0.10`, `--lr-head-p1 1e-3`, `--lr-head-p2 3e-4`, `--lr-backbone 2e-5`, `--temperature 2.0`, `--alpha-ce 0.5`, `--lambda-brier 0.25`, `--lambda-pair 0.35`, `--lambda-emd 0.15`, `--max-prompt-tokens 16384`, `--gradient-checkpointing`, `--adam8bit`, `--resume`, `--seed 17`.

- [ ] **Step 1: Write failing tests in `tests/test_train_pointer_v2.py`**

Write tests:
- `test_filter_degenerate_pointer_samples_drops_only_score_perm_pairs`: constructs choice perm, score perm, score cumulative, choice subset_renorm, and base rows; verifies ONLY `score` `permutation_equivariant` rows are dropped and `stats["dropped_score_perm"]` is exact. Also verifies real `data/exports/v1_3_bundle/datasets/v1_3/train_full_b2_plus_pure10k.jsonl` (if present on disk, `pytest.skip` if absent) filters `15444 → 15090` (`dropped_score_perm == 354`).
- `test_compute_two_phase_schedule_and_differential_optimizer`: verifies Phase 1 creates 1 param group (head only, backbone `requires_grad=False`, base `embed_tokens` frozen) and Phase 2 creates 2 param groups (`lr_backbone` and `lr_head`, base `embed_tokens` still frozen).
- `test_train_pointer_v2_two_phase_and_resume_smoke`: runs `run_pointer_training_loop` on CPU with the tiny synthetic `Qwen2Model` `PieDecisionPointerModel`, 16 synthetic bilingual samples (covering `choice`, `noul`, `score` + coupled `subset_renorm` & `permutation_equivariant` pairs), `epochs=2`, `phase1_steps=2`:
  1. Runs to step 2 (end of Phase 1), verifies `trainer_state.pt` records `"phase": 1` and `best_model/pointer_config.json` exists.
  2. Resumes with `resume=True` through completion of Phase 2, verifies Phase 2 unfreezes non-embedding backbone (`backbone_unfrozen_steps > 0`), base `embed_tokens` weights remain bit-for-bit identical to initial values, `summary.json` is written, and `best_model` reloads cleanly with `PieDecisionPointerModel.from_pretrained`.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_train_pointer_v2.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'scripts.train_pointer_v2'`

- [ ] **Step 3: Implement `scripts/train_pointer_v2.py`**

Implement `filter_degenerate_pointer_samples`, `compute_two_phase_schedule`, `build_pointer_optimizer_and_scheduler`, `run_pointer_training_loop`, and CLI `parse_args`/`main`:
- Explicitly save `"phase"`, `"epoch"`, `"global_step"`, `"completed_mbs_in_epoch"`, `"epoch_finished"`, `"best_nll"`, `"history"`, `"optimizer"`, `"scheduler"` in `trainer_state.pt`.
- On Phase 1 → Phase 2 boundary (`global_step == phase1_steps`), seamlessly rebuild optimizer & cosine scheduler for Phase 2 (differential LR, fresh optimizer states for newly unfrozen backbone params so state shapes always match on resume!).
- On resume: if saved `phase == 1` and `global_step < phase1_steps`, restore Phase 1 optimizer/scheduler; if `global_step >= phase1_steps`, enter Phase 2 and restore Phase 2 optimizer/scheduler only if checkpoint was already in `phase == 2`.
- Always encode training samples with `truncate_state=True` and `max_prompt_tokens=args.max_prompt_tokens` (`16384`), paired micro-batches via `plan_paired_micro_batches`, right-padded via `collate_pointer_batch`, and validate with `dev` (`six_cell_nll`) + optional `extra_dev` (`mean_nll`).

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_train_pointer_v2.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add scripts/train_pointer_v2.py tests/test_train_pointer_v2.py
git commit -m "Add two-phase portable trainer for PieDecision v2-Pointer"
```

---

### Task 6: Portable JevBench & EvalSafe Evaluator with Dual-Hash Compatibility (`scripts/eval_pointer_v2.py`)

**Files:**
- Create: `scripts/eval_pointer_v2.py`
- Test: `tests/test_eval_pointer_v2.py`

**Interfaces:**
- Consumes: `PointerPrompt`, `DEFAULT_POINTER_MAX_PROMPT_TOKENS`, `render_jevbench_pointer_prompt`, `evalsafe_row_to_pointer_prompt` from `piedecision.pointer_prompts`; `PointerScoringBackend` from `piedecision.pointer_serve`; `render_jevbench_prompt`, `scoring_result_to_jevbench_answer`, `compute_jevbench_gold_metrics` from `piedecision.jevbench_eval`; `compute_evalsafe_metrics` from `piedecision.evalsafe_eval`; `DecisionSample` & `compute_six_cell_nll` for optional `--dev-jsonl` check.
- Produces:
  - Dataclass: `UniqueJevBenchPointerPrompt(pointer_prompt_hash: str, compat_a1_prompt_hash: str, state_hash: str, question_type: str, pointer_prompt: PointerPrompt)`
  - Functions:
    - `collect_unique_jevbench_pointer_prompts(suite: str = "jevbench-240") -> list[UniqueJevBenchPointerPrompt]` (deduplicates by `pointer_prompt.prompt_hash`; computes `compat_a1_prompt_hash = render_jevbench_prompt(state, q).prompt_hash` when `K <= 26` else falls back to `pointer_prompt.prompt_hash`).
    - `make_cached_pointer_jevbench_callable(score_lookup: Mapping[str, ScoringResult], *, temperature_cal: float = 1.0) -> Callable[[Any, dict[str, Any]], dict[str, Any]]` (looks up by `render_jevbench_pointer_prompt(state, q).prompt_hash`).
    - `serialize_jevbench_pointer_scores(ups: Sequence[UniqueJevBenchPointerPrompt], scored: Sequence[ScoringResult], out_path: Path) -> None` (writes `.jsonl.gz` with `"prompt_hash": up.compat_a1_prompt_hash`, `"pointer_prompt_hash": up.pointer_prompt_hash`, `"prompt_version": "p2-v1"`, `"logp_vocab"`, `"valid_mass": 1.0`).
  - CLI flags: `--model-dir`, `--tag`, `--benchmark {jevbench,evalsafe,dev,all}` (default `all`), `--jevbench-suite {examples,jevbench-mini,jevbench-240}` (default `jevbench-240`), `--dev-jsonl`, `--temperature-cal 1.0`, `--max-prompt-tokens 16384`, `--batch-size 16`, `--max-batch-tokens 16384`, `--compile`, `--out-root data/runs`.

- [ ] **Step 1: Write failing tests in `tests/test_eval_pointer_v2.py`**

Write tests:
- `test_collect_unique_jevbench_pointer_prompts_and_dual_hash_compat`: runs `collect_unique_jevbench_pointer_prompts("examples")` (fast local `jevbench` suite, zero network!), scores with a tiny CPU `PointerScoringBackend`, writes `prompt_scores.jsonl.gz` via `serialize_jevbench_pointer_scores`, then loads that file back with `scripts.analyze_jevbench.load_prompt_scores` AND passes it to `piedecision.jevbench_eval.make_cached_jevbench_callable` — verifies zero `KeyError`s and exact probability parity with `make_cached_pointer_jevbench_callable`!
- `test_dual_hash_fallback_for_k_gt_26`: verifies when a synthetic `UniqueJevBenchPointerPrompt` has `K = 30`, `compat_a1_prompt_hash == pointer_prompt_hash` cleanly without raising `INVALID_SCHEMA`.
- `test_eval_pointer_v2_cli_parse`: verifies default `--max-prompt-tokens == 16384`, `--max-batch-tokens == 16384`, and `--benchmark all`.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_eval_pointer_v2.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'scripts.eval_pointer_v2'`

- [ ] **Step 3: Implement `scripts/eval_pointer_v2.py`**

Implement `UniqueJevBenchPointerPrompt`, `collect_unique_jevbench_pointer_prompts`, `make_cached_pointer_jevbench_callable`, `serialize_jevbench_pointer_scores`, and `main()` supporting `jevbench`, `evalsafe`, `dev`, and `all` with latency (`p50`/`p95` ms/batch & throughput) recorded in `summary.json`. Instantiate `PointerScoringBackend.from_pretrained(..., truncate_state=True)` for offline evaluation so rare oversized prompts truncate only state tokens.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_eval_pointer_v2.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add scripts/eval_pointer_v2.py tests/test_eval_pointer_v2.py
git commit -m "Add dual-hash JevBench and EvalSafe evaluator for v2-Pointer"
```

---

### Task 7: Colab L4 Stage-A Notebook & Full Repo Regression Verification

**Files:**
- Create: `notebooks/PieDecision_v2_Colab_L4_Pointer_0_8B.ipynb`
- Modify: `scripts/build_colab_packs.py:140-175` (include v2 notebook in `l4_pure10k_train_pack` so turnkey zip stays up to date)
- Test: `tests/test_pointer_notebook_and_regression.py`

**Interfaces:**
- Consumes: `scripts/train_pointer_v2.py`, `scripts/eval_pointer_v2.py`, `scripts/serve_systemone.py --backend pointer`.
- Produces: Turnkey Colab L4 notebook covering (1) GPU & `fla-core`/`causal_conv1d` setup + branch `v2` install, (2) Stage-A `0.8B` `Full-FT` (and toggleable `LoRA r=64` ablation) on `train_full_b2_plus_pure10k.jsonl` with `--max-prompt-tokens 16384` and Drive resume, (3) Official JevBench (`jevbench-mini`, `jevbench-240`) + EvalSafe (`N=3,287`) evaluation, (4) live HTTP `serve_systemone.py --backend pointer` + `jevbench check`, (5) automated Stage-A Go/No-Go comparison table vs `PieDecision-0.8B-v1.3` (`72.55` JevBench-240, `CHO 69.58`, `MEA 44.73`, `EvalSafe 75.57%` / `Brier 0.2362`).

- [ ] **Step 1: Write failing notebook structure test in `tests/test_pointer_notebook_and_regression.py`**

Verify `notebooks/PieDecision_v2_Colab_L4_Pointer_0_8B.ipynb` parses as valid nbformat v4 JSON, references `train_pointer_v2.py`, `eval_pointer_v2.py`, `serve_systemone.py`, `--backend pointer`, `--max-prompt-tokens 16384`, and prints the exact Stage-A Go/No-Go gate thresholds from the spec.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_pointer_notebook_and_regression.py -v`
Expected: FAIL with `FileNotFoundError`

- [ ] **Step 3: Create `notebooks/PieDecision_v2_Colab_L4_Pointer_0_8B.ipynb` and register it in `scripts/build_colab_packs.py`**

Create clean nbformat 4.5 notebook with clear markdown headers and executable cells matching the repo's existing Colab L4 conventions (Mount Drive, clone/checkout `v2`, install `.[serve,eval,train]` + `fla-core`, run `train_pointer_v2.py`, run `eval_pointer_v2.py`, run live `jevbench check`, print Stage-A Go/No-Go report). Add the new notebook entry to `l4_pure10k_entries` in `scripts/build_colab_packs.py`.

- [ ] **Step 4: Run full repo test suite and linter**

Run: `uv run pytest -v`
Expected: PASS (all 89 existing `v1.x` tests + all new `v2` tests green)

Run: `uv run ruff check src jobs tests scripts`
Expected: `All checks passed!`

- [ ] **Step 5: Commit**

```bash
git add notebooks/PieDecision_v2_Colab_L4_Pointer_0_8B.ipynb scripts/build_colab_packs.py tests/test_pointer_notebook_and_regression.py
git commit -m "Add Colab L4 Stage-A notebook for PieDecision 0.8B v2-Pointer"
```
