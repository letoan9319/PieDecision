"""Thread-safe inference backend for PieDecision v2-Pointer (`p2-v1`) models."""

from __future__ import annotations

import threading
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from piedecision.pointer_model import PieDecisionPointerModel
from piedecision.pointer_prompts import (
    DEFAULT_POINTER_MAX_PROMPT_TOKENS,
    POINTER_PROMPT_VERSION,
    EncodedPointerExample,
    PointerPrompt,
    collate_pointer_batch,
    encode_pointer_prompts_batch,
)
from piedecision.schema import ErrorCode, PieDecisionError
from piedecision.serve import ScoringResult
from piedecision.systemone import plan_token_budgeted_batches
from piedecision.tpu_utils import (
    DEFAULT_TPU_K_BUCKETS,
    DEFAULT_TPU_SEQ_BUCKETS,
    AcceleratorPreference,
    compute_cuda_static_batch_shape,
    compute_tpu_static_batch_shape,
    detect_accelerator,
    empty_accelerator_cache,
    infer_runtime_kind,
    is_oom_error,
    mark_cudagraph_step_begin,
    maybe_compile_for_accelerator,
)


@dataclass
class _QueuedBatchJob:
    """One caller request waiting on the single-worker cross-request GPU micro-batcher."""

    encoded: list[EncodedPointerExample]
    max_seq_len: int
    enqueue_t: float
    encode_ms: float
    done_event: threading.Event = field(default_factory=threading.Event)
    results: list[ScoringResult] | None = None
    error: BaseException | None = None
    stage_timings_ms: dict[str, float] | None = None


class PointerScoringBackend:
    """Thread-safe `ScoringBackend` for `PieDecisionPointerModel` using `p2-v1` or `p2-v2` prompts."""

    prompt_format: str = POINTER_PROMPT_VERSION

    def __init__(
        self,
        model: PieDecisionPointerModel,
        tokenizer: Any,
        *,
        max_prompt_tokens: int = DEFAULT_POINTER_MAX_PROMPT_TOKENS,
        batch_size: int = 16,
        max_batch_tokens: int = DEFAULT_POINTER_MAX_PROMPT_TOKENS,
        truncate_state: bool = False,
        compile_model: bool = False,
        compile_mode: str = "default",
        static_shape_buckets: bool | None = None,
        seq_buckets: Sequence[int] = DEFAULT_TPU_SEQ_BUCKETS,
        k_buckets: Sequence[int] = DEFAULT_TPU_K_BUCKETS,
        dynamic_batching: bool = False,
        dynamic_batch_wait_ms: float = 0.0,
        max_queue_size: int = 128,
        long_prompt_max_wait_ms: float = 50.0,
    ) -> None:
        self._eager_model: Any = model
        self.model: Any = model
        self.model.eval()
        self.prompt_format = str(getattr(model.config, "prompt_version", POINTER_PROMPT_VERSION))
        self.tokenizer = tokenizer
        self.max_prompt_tokens = int(max_prompt_tokens)
        self.batch_size = int(batch_size)
        self.max_batch_tokens = int(max_batch_tokens)
        self.truncate_state = bool(truncate_state)
        self._lock = threading.Lock()
        self._thread_local = threading.local()

        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(tokenizer, "eos_token_id", None)
        self.pad_id = int(pad_id) if pad_id is not None else 0

        first_param = next(model.parameters(), None)
        self.device = first_param.device if first_param is not None else torch.device("cpu")
        self.runtime_kind = infer_runtime_kind(self.device)
        self.compile_model = bool(compile_model)
        self.compile_mode = str(compile_mode or "default")
        cuda_uses_graphs = (
            self.compile_model
            and self.runtime_kind == "cuda"
            and self.compile_mode in ("reduce-overhead", "max-autotune")
        )
        self.static_shape_buckets = (
            (self.runtime_kind in ("torch_tpu", "torch_xla") or cuda_uses_graphs)
            if static_shape_buckets is None
            else bool(static_shape_buckets)
        )
        self.seq_buckets = tuple(int(x) for x in seq_buckets)
        self.k_buckets = tuple(int(x) for x in k_buckets)

        if self.compile_model:
            self.model = maybe_compile_for_accelerator(
                self._eager_model,
                self.device,
                compile_mode=self.compile_mode,
                dynamic=(False if self.static_shape_buckets else None),
            )
            if self.model is self._eager_model:
                self.compile_model = False

        self.dynamic_batching = bool(dynamic_batching)
        self.dynamic_batch_wait_ms = max(0.0, float(dynamic_batch_wait_ms))
        self.max_queue_size = max(1, int(max_queue_size))
        self.long_prompt_max_wait_ms = max(0.0, float(long_prompt_max_wait_ms))
        self._queue_cond = threading.Condition()
        self._pending_jobs: list[_QueuedBatchJob] = []
        self._closed = False
        self._worker_thread: threading.Thread | None = None
        if self.dynamic_batching:
            self._worker_thread = threading.Thread(
                target=self._gpu_worker_loop,
                name="piedecision-pointer-gpu-worker",
                daemon=True,
            )
            self._worker_thread.start()

    def close(self) -> None:
        """Stop the background dynamic micro-batching worker cleanly if running."""
        if not self.dynamic_batching:
            return
        with self._queue_cond:
            self._closed = True
            self._queue_cond.notify_all()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=5.0)

    def __enter__(self) -> PointerScoringBackend:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        *,
        max_prompt_tokens: int = DEFAULT_POINTER_MAX_PROMPT_TOKENS,
        batch_size: int = 16,
        max_batch_tokens: int = DEFAULT_POINTER_MAX_PROMPT_TOKENS,
        truncate_state: bool = False,
        compile_model: bool = False,
        compile_mode: str = "default",
        dtype: Any = None,
        device_map: Any = None,
        device_prefer: AcceleratorPreference = "auto",
        static_shape_buckets: bool | None = None,
        seq_buckets: Sequence[int] = DEFAULT_TPU_SEQ_BUCKETS,
        k_buckets: Sequence[int] = DEFAULT_TPU_K_BUCKETS,
        dynamic_batching: bool = False,
        dynamic_batch_wait_ms: float = 0.0,
        max_queue_size: int = 128,
        long_prompt_max_wait_ms: float = 50.0,
    ) -> PointerScoringBackend:
        """Load a saved `PieDecisionPointerModel` and its tokenizer from a local dir or HF Hub repo ID."""
        from transformers import AutoTokenizer

        runtime = detect_accelerator(device_prefer)
        resolved_dtype = dtype
        if resolved_dtype is None and runtime.kind != "cpu":
            resolved_dtype = runtime.dtype

        model = PieDecisionPointerModel.from_pretrained(
            model_dir,
            dtype=resolved_dtype,
            device_map=device_map,
        )
        if device_map is None and runtime.kind != "cpu":
            target_dev: Any = "cuda" if runtime.is_cuda else runtime.device
            model.backbone.to(target_dev)
            model.head.to(device=target_dev, dtype=torch.float32)
            if len(model.evidence_blocks) > 0:
                model.evidence_blocks.to(device=target_dev, dtype=torch.float32)

        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        return cls(
            model=model,
            tokenizer=tokenizer,
            max_prompt_tokens=max_prompt_tokens,
            batch_size=batch_size,
            max_batch_tokens=max_batch_tokens,
            truncate_state=truncate_state,
            compile_model=compile_model,
            compile_mode=compile_mode,
            static_shape_buckets=static_shape_buckets,
            seq_buckets=seq_buckets,
            k_buckets=k_buckets,
            dynamic_batching=dynamic_batching,
            dynamic_batch_wait_ms=dynamic_batch_wait_ms,
            max_queue_size=max_queue_size,
            long_prompt_max_wait_ms=long_prompt_max_wait_ms,
        )

    def get_last_stage_timings_ms(self) -> dict[str, float]:
        """Return CPU-measured per-stage latency (ms) of the latest call on this thread."""
        raw = getattr(self._thread_local, "last_stage_timings_ms", None)
        return dict(raw) if isinstance(raw, dict) else {}

    def _execute_encoded_batch(
        self,
        encoded: list[EncodedPointerExample],
    ) -> tuple[list[ScoringResult], float, float]:
        """Run token-budgeted collation, forward inference, and OOM half-split under `self._lock`."""
        collate_ms_acc = 0.0
        forward_ms_acc = 0.0
        batches = plan_token_budgeted_batches(
            [len(ex.input_ids) for ex in encoded],
            max_batch_size=self.batch_size,
            max_batch_tokens=self.max_batch_tokens,
        )
        results: list[ScoringResult | None] = [None] * len(encoded)

        orig_mod = getattr(self.model, "_orig_mod", self.model)
        ev_blocks = getattr(orig_mod, "evidence_blocks", ())
        use_evidence = len(ev_blocks) > 0
        ev_chunk_size = (
            int(getattr(orig_mod.config, "evidence_chunk_size", 16))
            if use_evidence
            else None
        )

        def _score_subbatch(idxs: list[int]) -> None:
            nonlocal collate_ms_acc, forward_ms_acc
            t_col0 = time.perf_counter()
            sub_encoded = [encoded[i] for i in idxs]
            if self.static_shape_buckets:
                if self.runtime_kind in ("torch_tpu", "torch_xla"):
                    static_b, static_t, static_k = compute_tpu_static_batch_shape(
                        [len(ex.input_ids) for ex in sub_encoded],
                        [len(ex.opt_end_positions) for ex in sub_encoded],
                        seq_buckets=self.seq_buckets,
                        k_buckets=self.k_buckets,
                        target_batch_size=self.batch_size,
                        max_batch_tokens=self.max_batch_tokens,
                    )
                else:
                    static_b, static_t, static_k = compute_cuda_static_batch_shape(
                        [len(ex.input_ids) for ex in sub_encoded],
                        [len(ex.opt_end_positions) for ex in sub_encoded],
                        seq_buckets=self.seq_buckets,
                        k_buckets=self.k_buckets,
                        target_batch_size=self.batch_size,
                    )
                collated = collate_pointer_batch(
                    sub_encoded,
                    pad_token_id=self.pad_id,
                    pad_to_seq_len=static_t,
                    pad_to_max_k=static_k,
                    pad_to_batch_size=static_b,
                    evidence_chunk_size=ev_chunk_size,
                )
            else:
                collated = collate_pointer_batch(
                    sub_encoded,
                    pad_token_id=self.pad_id,
                    evidence_chunk_size=ev_chunk_size,
                )
            collate_ms_acc += (time.perf_counter() - t_col0) * 1000.0
            try:
                t_fwd0 = time.perf_counter()
                input_ids = torch.as_tensor(
                    collated["input_ids"], dtype=torch.long, device=self.device
                )
                attention_mask = torch.as_tensor(
                    collated["attention_mask"], dtype=torch.long, device=self.device
                )
                marker_types = torch.as_tensor(
                    collated["marker_types"], dtype=torch.long, device=self.device
                )
                opt_end_positions = torch.as_tensor(
                    collated["opt_end_positions"], dtype=torch.long, device=self.device
                )
                option_mask = torch.as_tensor(
                    collated["option_mask"], dtype=torch.bool, device=self.device
                )
                decide_positions = torch.as_tensor(
                    collated["decide_positions"], dtype=torch.long, device=self.device
                )

                forward_kwargs: dict[str, Any] = {}
                if "option_code_indices" in collated:
                    forward_kwargs["option_code_indices"] = torch.as_tensor(
                        collated["option_code_indices"], dtype=torch.long, device=self.device
                    )
                if "has_lm_anchor" in collated:
                    forward_kwargs["has_lm_anchor"] = torch.as_tensor(
                        collated["has_lm_anchor"], dtype=torch.bool, device=self.device
                    )
                if "state_spans" in collated:
                    forward_kwargs["state_spans"] = torch.as_tensor(
                        collated["state_spans"], dtype=torch.long, device=self.device
                    )
                if "state_num_chunks" in collated:
                    forward_kwargs["state_num_chunks"] = int(collated["state_num_chunks"])

                model_call_kwargs = dict(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    marker_types=marker_types,
                    opt_end_positions=opt_end_positions,
                    option_mask=option_mask,
                    decide_positions=decide_positions,
                    **forward_kwargs,
                )
                if self.compile_model:
                    mark_cudagraph_step_begin(self.device)
                try:
                    raw_logits = self.model(**model_call_kwargs)
                except Exception as compile_exc:
                    if not self.compile_model or is_oom_error(compile_exc):
                        raise
                    warnings.warn(
                        f"Compiled pointer forward failed ({compile_exc}); falling back to eager execution.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    self.compile_model = False
                    self.model = self._eager_model
                    raw_logits = self.model(**model_call_kwargs)
                if self.compile_model and self.runtime_kind == "cuda":
                    raw_logits = raw_logits.clone()
                logits = raw_logits.float()
                real_b = len(sub_encoded)
                real_logits = logits[:real_b]
                real_mask = option_mask[:real_b]
                masked_logits = real_logits.masked_fill(~real_mask, float("-inf"))
                logp_np = (
                    torch.log_softmax(masked_logits, dim=-1)
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
                forward_ms_acc += (time.perf_counter() - t_fwd0) * 1000.0

                for row_i, orig_i in enumerate(idxs):
                    k = len(encoded[orig_i].opt_end_positions)
                    results[orig_i] = ScoringResult(
                        logp_vocab=logp_np[row_i, :k].copy(),
                        valid_mass=1.0,
                    )
            except Exception as exc:
                if not is_oom_error(exc):
                    raise
                empty_accelerator_cache(self.device)
                if len(idxs) == 1:
                    raise
                mid = len(idxs) // 2
                _score_subbatch(idxs[:mid])
                _score_subbatch(idxs[mid:])

        with torch.inference_mode():
            for idxs in batches:
                _score_subbatch(idxs)

        return [r for r in results if r is not None], collate_ms_acc, forward_ms_acc

    def _select_next_dynamic_jobs(self) -> list[_QueuedBatchJob]:
        """Pop the next coalesced micro-batch (short-first with long-prompt anti-starvation cap)."""
        now = time.perf_counter()
        max_wait_s = self.long_prompt_max_wait_ms / 1000.0
        self._pending_jobs.sort(
            key=lambda j: (
                0 if (now - j.enqueue_t) >= max_wait_s else 1,
                j.max_seq_len,
                j.enqueue_t,
            )
        )
        selected: list[_QueuedBatchJob] = []
        remaining: list[_QueuedBatchJob] = []
        cur_prompts = 0
        cur_max_len = 0
        for job in self._pending_jobs:
            job_n = len(job.encoded)
            proj_prompts = cur_prompts + job_n
            proj_max_len = max(cur_max_len, job.max_seq_len)
            fits_items = proj_prompts <= self.batch_size
            fits_tokens = (
                self.max_batch_tokens <= 0 or proj_prompts * proj_max_len <= self.max_batch_tokens
            )
            if not selected or (fits_items and fits_tokens):
                selected.append(job)
                cur_prompts = proj_prompts
                cur_max_len = proj_max_len
            else:
                remaining.append(job)
        self._pending_jobs = remaining
        return selected

    def _gpu_worker_loop(self) -> None:
        """Single GPU worker coalescing concurrent requests (0 ms wait when idle by default)."""
        wait_s = self.dynamic_batch_wait_ms / 1000.0
        while True:
            with self._queue_cond:
                while not self._pending_jobs and not self._closed:
                    self._queue_cond.wait()
                if self._closed and not self._pending_jobs:
                    return
                if wait_s > 0.0 and not self._closed:
                    deadline = min(j.enqueue_t for j in self._pending_jobs) + wait_s
                    while not self._closed:
                        total_pending = sum(len(j.encoded) for j in self._pending_jobs)
                        if total_pending >= self.batch_size:
                            break
                        rem = deadline - time.perf_counter()
                        if rem <= 0.0:
                            break
                        self._queue_cond.wait(timeout=rem)
                selected = self._select_next_dynamic_jobs()

            if not selected:
                continue

            exec_start_t = time.perf_counter()
            all_encoded: list[EncodedPointerExample] = []
            slices: list[tuple[int, int]] = []
            for job in selected:
                st = len(all_encoded)
                all_encoded.extend(job.encoded)
                slices.append((st, len(all_encoded)))

            try:
                with self._lock:
                    all_results, collate_ms, forward_ms = self._execute_encoded_batch(all_encoded)
                total_prompts = float(len(all_encoded))
                total_reqs = float(len(selected))
                for job, (st, en) in zip(selected, slices, strict=True):
                    q_wait_ms = max(0.0, (exec_start_t - job.enqueue_t) * 1000.0)
                    job.results = all_results[st:en]
                    job.stage_timings_ms = {
                        "encode_ms": round(job.encode_ms, 4),
                        "lock_wait_ms": round(q_wait_ms, 4),
                        "queue_wait_ms": round(q_wait_ms, 4),
                        "collate_ms": round(collate_ms, 4),
                        "forward_ms": round(forward_ms, 4),
                        "coalesced_batch_size": total_prompts,
                        "coalesced_requests": total_reqs,
                    }
                    job.done_event.set()
            except BaseException as exc:  # noqa: BLE001
                for job in selected:
                    job.error = exc
                    job.done_event.set()

    def score_pointer_batch(self, prompts: list[PointerPrompt]) -> list[ScoringResult]:
        """Encode, token-budget pack (or dynamically coalesce), score in FP32, and return canonical log-probs."""
        if not prompts:
            self._thread_local.last_stage_timings_ms = {
                "encode_ms": 0.0,
                "lock_wait_ms": 0.0,
                "collate_ms": 0.0,
                "forward_ms": 0.0,
            }
            return []

        t_enc0 = time.perf_counter()
        encoded = encode_pointer_prompts_batch(
            prompts,
            self.tokenizer,
            max_prompt_tokens=self.max_prompt_tokens,
            truncate_state=self.truncate_state,
        )
        encode_ms = (time.perf_counter() - t_enc0) * 1000.0

        if self.dynamic_batching:
            job = _QueuedBatchJob(
                encoded=encoded,
                max_seq_len=max(len(ex.input_ids) for ex in encoded),
                enqueue_t=time.perf_counter(),
                encode_ms=encode_ms,
            )
            with self._queue_cond:
                if self._closed:
                    raise PieDecisionError(
                        ErrorCode.INFERENCE_ERROR,
                        "PointerScoringBackend worker is closed",
                    )
                if len(self._pending_jobs) >= self.max_queue_size:
                    raise PieDecisionError(
                        ErrorCode.INFERENCE_ERROR,
                        f"Pointer dynamic batching queue full ({self.max_queue_size} pending requests)",
                        {"max_queue_size": self.max_queue_size},
                    )
                self._pending_jobs.append(job)
                self._queue_cond.notify_all()

            job.done_event.wait()
            if job.error is not None:
                raise job.error
            if job.stage_timings_ms is not None:
                self._thread_local.last_stage_timings_ms = job.stage_timings_ms
            return list(job.results or [])

        t_lock0 = time.perf_counter()
        with self._lock:
            lock_wait_ms = (time.perf_counter() - t_lock0) * 1000.0
            results, collate_ms_acc, forward_ms_acc = self._execute_encoded_batch(encoded)
            self._thread_local.last_stage_timings_ms = {
                "encode_ms": round(encode_ms, 4),
                "lock_wait_ms": round(lock_wait_ms, 4),
                "collate_ms": round(collate_ms_acc, 4),
                "forward_ms": round(forward_ms_acc, 4),
                "coalesced_batch_size": float(len(encoded)),
            }
            return results

    def score_batch(self, prompts: list[Any]) -> list[ScoringResult]:
        """Score a batch of `PointerPrompt` items (delegates to `score_pointer_batch`)."""
        return self.score_pointer_batch(prompts)
