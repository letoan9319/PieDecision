"""Production & Colab HTTP server exposing TypeSafe / JevBench `POST /v1/systemone`.

Serves merged BF16 PieDecision weights (or base + LoRA adapter under `--backend transformers`)
using PieDecision's canonical `a1-v1` single-token logprob scoring contract.

Examples:
  # 1. Production GPU server via vLLM (lowest latency, Automatic Prefix Caching)
  python scripts/serve_systemone.py \
      --model letoan9319/PieDecision-4B-v1.3 \
      --model-name piedecision-4b-v1.3 \
      --backend vllm --host 0.0.0.0 --port 8000

  # 2. Colab L4 / local verification via Hugging Face Transformers
  python scripts/serve_systemone.py \
      --model /content/drive/MyDrive/PieDecision/pure10k_bundled/merged/standard_4b_v1_3 \
      --model-name piedecision-4b-v1.3 \
      --backend transformers --batch-size 16 --port 8000

  # 3. Verify with official JevBench CLI
  jevbench check --url http://127.0.0.1:8000/v1/systemone --model piedecision-4b-v1.3
  jevbench eval  --url http://127.0.0.1:8000/v1/systemone --model piedecision-4b-v1.3 --suite jevbench-240
"""

from __future__ import annotations

import argparse
import os
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from piedecision.jevbench_eval import EXTENDED_CODES
from piedecision.prompts import RenderedPrompt
from piedecision.scoring import depermute_logprobs, valid_mass_from_logp
from piedecision.serve import DecisionService, ScoringResult, create_fastapi_app
from piedecision.systemone import (
    SystemOneHandler,
    build_stdlib_systemone_server,
    plan_token_budgeted_batches,
)


def derive_default_model_name(model_ref: str) -> str:
    """Derive a clean lowercase advertised model ID from a HF repo ID or local path."""
    cleaned = model_ref.rstrip("/\\")
    leaf = Path(cleaned).name if cleaned else "piedecision"
    return leaf.lower()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Serve PieDecision on POST /v1/systemone")
    p.add_argument(
        "--model",
        required=True,
        help="Hugging Face repo ID or local merged BF16 model directory",
    )
    p.add_argument(
        "--model-name",
        default="",
        help="Advertised model ID for POST /v1/systemone (default: derived from --model)",
    )
    p.add_argument(
        "--backend",
        choices=["vllm", "transformers", "pointer"],
        default="vllm",
        help="Inference backend (vllm for v1.x production; transformers for Colab/LoRA; pointer for v2 p2-v1)",
    )
    p.add_argument("--adapter-dir", default="", help="Optional PEFT adapter dir (transformers only)")
    p.add_argument("--load-in-4bit", action="store_true", help="4-bit NF4 load (transformers only)")
    p.add_argument("--temperature-cal", type=float, default=1.0, help="Calibration temperature")
    p.add_argument("--min-valid-mass", type=float, default=0.80)
    p.add_argument("--reject-low-valid-mass", action="store_true")
    p.add_argument("--max-model-len", type=int, default=2049)
    p.add_argument(
        "--max-prompt-tokens",
        type=int,
        default=16384,
        help="Max prompt tokens for --backend pointer (default: 16384)",
    )
    p.add_argument(
        "--compile",
        action="store_true",
        help="Enable torch.compile for --backend pointer",
    )
    p.add_argument(
        "--compile-mode",
        choices=["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"],
        default="reduce-overhead",
        help="torch.compile mode on CUDA when --compile is set (default: reduce-overhead for CUDA Graphs)",
    )
    p.add_argument(
        "--device",
        choices=["auto", "tpu", "cuda", "cpu"],
        default="auto",
        help="Target accelerator for --backend pointer ('auto' prefers torch_tpu -> torch_xla -> cuda -> cpu)",
    )
    p.add_argument(
        "--static-shape-buckets",
        "--tpu-static-shapes",
        dest="tpu_static_shapes",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Pad batches to static (B, T, K) buckets under --backend pointer (auto on TPU and CUDA reduce-overhead)",
    )
    p.add_argument("--max-num-seqs", type=int, default=16)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument(
        "--dynamic-batching",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Coalesce concurrent HTTP requests into shared GPU micro-batches under --backend pointer (default: True; 0 ms wait when idle)",
    )
    p.add_argument(
        "--dynamic-batch-wait-ms",
        type=float,
        default=0.0,
        help="Optional coalescing wait window in ms when GPU is idle (default: 0.0 = dispatch immediately)",
    )
    p.add_argument(
        "--max-queue-size",
        type=int,
        default=128,
        help="Max pending concurrent requests queued for dynamic batching before backpressure rejection",
    )
    p.add_argument(
        "--long-prompt-max-wait-ms",
        type=float,
        default=50.0,
        help="Anti-starvation wait cap (ms) promoting aged long prompts ahead of short-first ordering",
    )
    p.add_argument(
        "--max-batch-tokens",
        type=int,
        default=None,
        help="Max padded tokens per batch (default: 16384 for --backend pointer, 8192 otherwise)",
    )
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument(
        "--api-key",
        default=os.environ.get("SYSTEMONE_API_KEY", ""),
        help="Optional Bearer API key (or set SYSTEMONE_API_KEY env var)",
    )
    p.add_argument(
        "--strict-model-name",
        action="store_true",
        help="Return HTTP 404 when request 'model' does not exactly match --model-name",
    )
    p.add_argument(
        "--server",
        choices=["auto", "uvicorn", "stdlib"],
        default="auto",
        help="HTTP server transport ('auto' prefers FastAPI+Uvicorn, falls back to stdlib HTTP)",
    )
    args = p.parse_args(list(argv) if argv is not None else None)
    if args.max_batch_tokens is None:
        args.max_batch_tokens = 16384 if args.backend == "pointer" else 8192
    return args


class ModelScoringBackend:
    """Thread-safe vLLM or Transformers `ScoringBackend` for PieDecision A1 prompts."""

    def __init__(
        self,
        *,
        model: str,
        backend: str = "vllm",
        adapter_dir: str = "",
        load_in_4bit: bool = False,
        max_model_len: int = 2049,
        max_num_seqs: int = 16,
        gpu_memory_utilization: float = 0.90,
        batch_size: int = 16,
        max_batch_tokens: int = 8192,
    ) -> None:
        from transformers import AutoTokenizer

        self.backend_name = backend
        self.max_model_len = int(max_model_len)
        self.batch_size = int(batch_size)
        self.max_batch_tokens = int(max_batch_tokens)
        self._lock = threading.Lock()

        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.tokenizer.padding_side = "right"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.pad_id = int(self.tokenizer.pad_token_id)
        self.code_map = {
            c: int(self.tokenizer.encode(c, add_special_tokens=False)[0]) for c in EXTENDED_CODES
        }

        if backend == "vllm":
            if adapter_dir:
                raise ValueError("--adapter-dir requires --backend transformers (or merge to BF16 first)")
            from vllm import LLM

            kw: dict[str, Any] = {
                "dtype": "bfloat16",
                "max_model_len": self.max_model_len,
                "max_num_seqs": int(max_num_seqs),
                "gpu_memory_utilization": float(gpu_memory_utilization),
                "enable_prefix_caching": True,
                "logprobs_mode": "raw_logprobs",
            }
            try:
                self.llm = LLM(model=model, language_model_only=True, **kw)
            except TypeError:
                self.llm = LLM(model=model, **kw)
            self.model = None
            self.device = None
        else:
            import torch
            from transformers import AutoModelForCausalLM

            load_kw: dict[str, Any] = {"device_map": "auto"}
            if load_in_4bit:
                from transformers import BitsAndBytesConfig

                load_kw["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=(
                        torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                    ),
                    bnb_4bit_use_double_quant=True,
                )
            else:
                load_kw["dtype"] = (
                    torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                )
            try:
                from transformers import Qwen3_5ForCausalLM

                try:
                    base = Qwen3_5ForCausalLM.from_pretrained(model, use_kernels=False, **load_kw)
                except TypeError:
                    base = Qwen3_5ForCausalLM.from_pretrained(model, **load_kw)
            except Exception:
                base = AutoModelForCausalLM.from_pretrained(model, **load_kw)
            if adapter_dir:
                from peft import PeftModel

                base = PeftModel.from_pretrained(base, adapter_dir)
            base.eval()
            self.model = base
            self.llm = None
            self.device = next(base.parameters()).device

    def _tokenize(self, prompts: list[RenderedPrompt]) -> tuple[list[list[int]], list[list[int]]]:
        pids_list: list[list[int]] = []
        tids_list: list[list[int]] = []
        for rp in prompts:
            try:
                txt = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": rp.user_prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                txt = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": rp.user_prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            pids = list(self.tokenizer.encode(txt, add_special_tokens=False))[
                : self.max_model_len - 1
            ]
            tids = [self.code_map[c] for c in rp.codes_by_option]
            pids_list.append(pids)
            tids_list.append(tids)
        return pids_list, tids_list

    def score_batch(self, prompts: list[RenderedPrompt]) -> list[ScoringResult]:
        pids_list, tids_list = self._tokenize(prompts)
        with self._lock:
            if self.llm is not None:
                from vllm import SamplingParams
                from vllm.inputs import TokensPrompt

                token_prompts = [TokensPrompt(prompt_token_ids=p) for p in pids_list]
                params = [
                    SamplingParams(max_tokens=1, temperature=0.0, logprob_token_ids=t)
                    for t in tids_list
                ]
                res = self.llm.generate(token_prompts, sampling_params=params, use_tqdm=False)
                out: list[ScoringResult] = []
                for o, tids in zip(res, tids_list, strict=True):
                    step0 = o.outputs[0].logprobs[0]
                    raw_map = {int(tid): float(obj.logprob) for tid, obj in step0.items()}
                    lp = depermute_logprobs(raw_map, tids)
                    out.append(ScoringResult(logp_vocab=lp, valid_mass=valid_mass_from_logp(lp)))
                return out

            import torch

            assert self.model is not None
            inner = (
                self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
            )
            backbone = getattr(inner, "model", None)
            lm_head = getattr(inner, "lm_head", None)
            batches = plan_token_budgeted_batches(
                [len(p) for p in pids_list],
                max_batch_size=self.batch_size,
                max_batch_tokens=self.max_batch_tokens,
            )
            results: list[ScoringResult | None] = [None] * len(pids_list)

            def _score_subbatch(idxs: list[int]) -> None:
                sub_p = [pids_list[i] for i in idxs]
                sub_t = [tids_list[i] for i in idxs]
                mlen = max(len(p) for p in sub_p)
                try:
                    inp = torch.tensor(
                        [p + [self.pad_id] * (mlen - len(p)) for p in sub_p],
                        dtype=torch.long,
                        device=self.device,
                    )
                    am = torch.tensor(
                        [[1] * len(p) + [0] * (mlen - len(p)) for p in sub_p],
                        dtype=torch.long,
                        device=self.device,
                    )
                    lpos = torch.tensor(
                        [len(p) - 1 for p in sub_p], dtype=torch.long, device=self.device
                    )
                    b_idx = torch.arange(len(sub_p), device=self.device)
                    if backbone is not None and lm_head is not None:
                        h = backbone(
                            input_ids=inp, attention_mask=am, use_cache=False
                        ).last_hidden_state
                        logits = lm_head(h[b_idx, lpos, :]).float()
                    else:
                        logits = (
                            self.model(input_ids=inp, attention_mask=am, use_cache=False)
                            .logits[b_idx, lpos, :]
                            .float()
                        )
                    lse = torch.logsumexp(logits, dim=-1)
                    for row_i, (orig_i, tids) in enumerate(zip(idxs, sub_t, strict=True)):
                        t_t = torch.tensor(tids, dtype=torch.long, device=self.device)
                        ell = (logits[row_i, t_t] - lse[row_i]).cpu().numpy().astype(np.float32)
                        results[orig_i] = ScoringResult(
                            logp_vocab=ell, valid_mass=valid_mass_from_logp(ell)
                        )
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if len(idxs) == 1:
                        raise
                    mid = len(idxs) // 2
                    _score_subbatch(idxs[:mid])
                    _score_subbatch(idxs[mid:])

            with torch.inference_mode():
                for idxs in batches:
                    _score_subbatch(idxs)
            return [r for r in results if r is not None]


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    model_name = args.model_name.strip() or derive_default_model_name(args.model)
    api_key = args.api_key.strip() or None

    print(
        f"[serve_systemone] Loading model={args.model} as model_name={model_name!r} "
        f"backend={args.backend} T_cal={args.temperature_cal}",
        flush=True,
    )
    backend: Any
    if args.backend == "pointer":
        from piedecision.pointer_serve import PointerScoringBackend

        backend = PointerScoringBackend.from_pretrained(
            args.model,
            max_prompt_tokens=args.max_prompt_tokens,
            batch_size=args.batch_size,
            max_batch_tokens=args.max_batch_tokens,
            truncate_state=False,
            compile_model=args.compile,
            compile_mode=args.compile_mode,
            device_prefer=args.device,
            static_shape_buckets=args.tpu_static_shapes,
            dynamic_batching=args.dynamic_batching,
            dynamic_batch_wait_ms=args.dynamic_batch_wait_ms,
            max_queue_size=args.max_queue_size,
            long_prompt_max_wait_ms=args.long_prompt_max_wait_ms,
        )
        orig_model = getattr(backend.model, "_orig_mod", backend.model)
        backbone_param = next(orig_model.backbone.parameters(), None)
        backbone_dtype = backbone_param.dtype if backbone_param is not None else None
        kernel_info = None
        if backend.runtime_kind == "cuda":
            from piedecision.distill import verify_qwen35_kernels

            kernel_info = verify_qwen35_kernels()
        print(
            f"[serve_systemone] Pointer backend ready device={backend.device} "
            f"runtime={backend.runtime_kind} compile={backend.compile_model} "
            f"compile_mode={backend.compile_mode} static_buckets={backend.static_shape_buckets} "
            f"dynamic_batching={backend.dynamic_batching} wait_ms={backend.dynamic_batch_wait_ms} "
            f"backbone_dtype={backbone_dtype} max_batch_tokens={args.max_batch_tokens} "
            f"kernels={kernel_info}",
            flush=True,
        )
    else:
        backend = ModelScoringBackend(
            model=args.model,
            backend=args.backend,
            adapter_dir=args.adapter_dir,
            load_in_4bit=args.load_in_4bit,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            gpu_memory_utilization=args.gpu_memory_utilization,
            batch_size=args.batch_size,
            max_batch_tokens=args.max_batch_tokens,
        )
    service = DecisionService(
        backend=backend,
        temperature_cal=args.temperature_cal,
        min_valid_mass=args.min_valid_mass,
        reject_low_valid_mass=args.reject_low_valid_mass,
        observe_only=False,
    )

    close_backend = getattr(backend, "close", None)
    use_uvicorn = args.server in ("auto", "uvicorn")
    if use_uvicorn:
        try:
            import uvicorn

            app = create_fastapi_app(
                service,
                model_name=model_name,
                api_key=api_key,
                strict_model_name=args.strict_model_name,
            )
            print(
                f"[serve_systemone] Serving FastAPI+Uvicorn at http://{args.host}:{args.port}/v1/systemone",
                flush=True,
            )
            try:
                uvicorn.run(app, host=args.host, port=args.port, log_level="info")
            finally:
                if callable(close_backend):
                    close_backend()
            return
        except ImportError:
            if args.server == "uvicorn":
                if callable(close_backend):
                    close_backend()
                raise
            print(
                "[serve_systemone] fastapi/uvicorn not installed; falling back to stdlib HTTP server",
                flush=True,
            )

    handler = SystemOneHandler(
        service,
        default_model_name=model_name,
        strict_model_name=args.strict_model_name,
        api_key=api_key,
    )
    server = build_stdlib_systemone_server(handler, host=args.host, port=args.port, quiet=False)
    print(
        f"[serve_systemone] Serving stdlib HTTP at http://{args.host}:{args.port}/v1/systemone",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if callable(close_backend):
            close_backend()


if __name__ == "__main__":
    main()
