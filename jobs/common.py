"""Shared Modal volumes, separated images, cost tracking, and verified tokenizer helpers."""

from __future__ import annotations

import gc
import hashlib
import inspect
import json
import os
from collections.abc import Mapping, Set
from pathlib import Path
from typing import Any

import modal

from piedecision.config import load_experiment_config, load_models_config
from piedecision.prompts import RenderedPrompt, VerifiedCodeTokens, verify_option_code_tokens
from piedecision.schema import ErrorCode, PieDecisionError

MODEL_CACHE_DIR = "/vol/models"
DATASETS_DIR = "/vol/datasets"
RUNS_DIR = "/vol/runs"
GPU_HF_HOME = "/tmp/hf_home"

MODEL_CACHE_VOL = modal.Volume.from_name("piedecision-model-cache", create_if_missing=True)
DATASETS_VOL = modal.Volume.from_name("piedecision-datasets", create_if_missing=True)
RUNS_VOL = modal.Volume.from_name("piedecision-runs", create_if_missing=True)

BUDGET_CHECKPOINT_H100_HOURS = 2.0

MODAL_RATES_USD_PER_SEC = {
    "H100": 0.001192,
    "L4": 0.000206,
    "L40S": 0.000553,
    "CPU_CORE": 0.0000131,
    "MEMORY_GIB": 0.00000222,
}


def optional_hf_secrets() -> list[modal.Secret]:
    """Attach a Modal HF secret only when HF_MODAL_SECRET_NAME is explicitly set."""
    secret_name = os.environ.get("HF_MODAL_SECRET_NAME", "").strip()
    if not secret_name:
        return []
    return [modal.Secret.from_name(secret_name)]


def _attach_project_files(image: modal.Image) -> modal.Image:
    configs_dir = Path(__file__).resolve().parent.parent / "configs"
    img = image.add_local_python_source("piedecision", "jobs")
    if configs_dir.is_dir():
        img = img.add_local_dir(str(configs_dir), remote_path="/app/configs")
    return img


def cpu_image() -> modal.Image:
    """Lightweight CPU image for model snapshot caching and dataset preparation."""
    base = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "pydantic>=2.9,<3.0",
            "numpy>=2.0,<3.0",
            "pyarrow>=18.0",
            "huggingface-hub>=0.27",
            "tokenizers>=0.20,<1.0",
            "tiktoken>=0.8",
        )
        .env({"HF_XET_HIGH_PERFORMANCE": "1", "HF_HOME": GPU_HF_HOME})
    )
    return _attach_project_files(base)


def qwen38_vllm_image() -> modal.Image:
    """Dedicated Qwen3.8/Qwen3.5 vLLM scoring image (isolated from Qwen4 dependencies)."""
    base = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "vllm>=0.8.0",
            "transformers>=4.51.0",
            "accelerate>=1.0.0",
            "pydantic>=2.9,<3.0",
            "numpy>=2.0,<3.0",
            "pyarrow>=18.0",
            "huggingface-hub>=0.27",
            "tokenizers>=0.20,<1.0",
            "tiktoken>=0.8",
        )
        .env(
            {
                "HF_XET_HIGH_PERFORMANCE": "1",
                "HF_HOME": GPU_HF_HOME,
                "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            }
        )
    )
    return _attach_project_files(base)


def jevbench_vllm_image() -> modal.Image:
    """Qwen3.5 vLLM scoring image layered with jevbench==0.1.0 for official JevBench runs."""
    base = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "vllm>=0.8.0",
            "transformers>=4.51.0",
            "accelerate>=1.0.0",
            "pydantic>=2.9,<3.0",
            "numpy>=2.0,<3.0",
            "pyarrow>=18.0",
            "huggingface-hub>=0.27",
            "tokenizers>=0.20,<1.0",
            "tiktoken>=0.8",
        )
        .env(
            {
                "HF_XET_HIGH_PERFORMANCE": "1",
                "HF_HOME": GPU_HF_HOME,
                "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            }
        )
        .pip_install("jevbench==0.1.0")
    )
    return _attach_project_files(base)


def qwen4_vllm_image() -> modal.Image:
    """Dedicated Qwen4-35B-A3B-FP8 vLLM scoring image with Qwen4 tiktoken & FP8 dependencies."""
    base = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "vllm>=0.8.0",
            "transformers>=4.51.0",
            "accelerate>=1.0.0",
            "pydantic>=2.9,<3.0",
            "numpy>=2.0,<3.0",
            "pyarrow>=18.0",
            "huggingface-hub>=0.27",
            "tokenizers>=0.20,<1.0",
            "tiktoken>=0.12.0",
        )
        .env(
            {
                "HF_XET_HIGH_PERFORMANCE": "1",
                "HF_HOME": GPU_HF_HOME,
                "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            }
        )
    )
    return _attach_project_files(base)


def teacher_vllm_image() -> modal.Image:
    """Default vLLM scoring image alias used by benchmark jobs."""
    return qwen38_vllm_image()


def train_qwen35_image() -> modal.Image:
    """Dedicated student training image with matching CUDA 12.8 + Gated DeltaNet kernels."""
    base = (
        modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
        .apt_install("git", "build-essential")
        .pip_install(
            "torch>=2.7.0",
            extra_options="--index-url https://download.pytorch.org/whl/cu128",
        )
        .pip_install(
            "transformers>=4.51.0",
            "peft>=0.15.0",
            "accelerate>=1.0.0",
            "kernels",
            "pydantic>=2.9,<3.0",
            "numpy>=2.0,<3.0",
            "pyarrow>=18.0",
            "huggingface-hub>=0.27",
            "tokenizers>=0.20,<1.0",
            "tiktoken>=0.8",
            "packaging",
            "wheel",
            "ninja",
        )
        .env(
            {
                "CC": "gcc",
                "CXX": "g++",
                "CUDA_HOME": "/usr/local/cuda",
                "TORCH_CUDA_ARCH_LIST": "9.0",
                "MAX_JOBS": "4",
                "HF_XET_HIGH_PERFORMANCE": "1",
                "HF_HOME": GPU_HF_HOME,
            }
        )
        .pip_install(
            "causal-conv1d",
            "flash-linear-attention",
            extra_options="--no-build-isolation",
        )
    )
    return _attach_project_files(base)


def model_snapshot_dir(model_key: str, revision: str) -> Path:
    return Path(MODEL_CACHE_DIR) / model_key / revision


def build_run_config_hash(config: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 hash of a run configuration dictionary."""
    payload = json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def estimate_container_rate_usd_per_sec(
    *,
    gpu: str | None,
    cpu: float,
    memory_mib: int,
) -> float:
    """Compute Modal container USD/sec rate using Section 9.1 pricing formula."""
    gpu_rate = 0.0
    if gpu:
        base_gpu = gpu.rstrip("!").split(":")[0].upper()
        if base_gpu not in MODAL_RATES_USD_PER_SEC:
            raise ValueError(f"Unknown Modal GPU tier for cost estimate: {gpu!r}")
        gpu_rate = MODAL_RATES_USD_PER_SEC[base_gpu]
    memory_gib = memory_mib / 1024.0
    return (
        gpu_rate
        + float(cpu) * MODAL_RATES_USD_PER_SEC["CPU_CORE"]
        + memory_gib * MODAL_RATES_USD_PER_SEC["MEMORY_GIB"]
    )


def compute_cost_summary(
    *,
    gpu: str | None,
    cpu: float,
    memory_mib: int,
    billable_seconds: float,
    unique_accepted_decisions: int,
) -> dict[str, Any]:
    """Compute estimated container cost, USD/1k valid decisions, and 2h H100 budget gate check."""
    rate_s = estimate_container_rate_usd_per_sec(gpu=gpu, cpu=cpu, memory_mib=memory_mib)
    cost_usd = rate_s * float(billable_seconds)
    usd_per_1k = (
        (1000.0 * cost_usd / unique_accepted_decisions)
        if unique_accepted_decisions > 0
        else float("inf")
    )
    is_h100 = bool(gpu and gpu.upper().startswith("H100"))
    exceeds_checkpoint = is_h100 and (billable_seconds / 3600.0) > BUDGET_CHECKPOINT_H100_HOURS
    return {
        "gpu": gpu,
        "cpu": cpu,
        "memory_mib": memory_mib,
        "rate_usd_per_sec": rate_s,
        "billable_seconds": float(billable_seconds),
        "cost_usd": cost_usd,
        "unique_accepted_decisions": unique_accepted_decisions,
        "usd_per_1k_valid": usd_per_1k,
        "exceeds_h100_checkpoint": exceeds_checkpoint,
    }


def _candidate_thinking_kwargs(model_spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw_kwargs = dict(model_spec.get("thinking_disable_kwargs", {}))
    fallback_effort = raw_kwargs.pop("fallback_reasoning_effort", None)
    candidates: list[dict[str, Any]] = [raw_kwargs]
    if fallback_effort is not None and "reasoning_effort" in raw_kwargs:
        alt = dict(raw_kwargs)
        alt["reasoning_effort"] = fallback_effort
        candidates.append(alt)
    return candidates


def render_chat_prefix_no_thinking(
    tokenizer: Any,
    user_prompt: str,
    model_spec: Mapping[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Render official chat template prefix ending at assistant turn with thinking disabled.

    Probes `thinking_disable_kwargs` cleanly (including Qwen4 `reasoning_effort="off"` with
    fallback) and refuses to proceed if an open `<think>` tag leaks into the prefix.
    """
    messages = [{"role": "user", "content": user_prompt}]
    candidates = _candidate_thinking_kwargs(model_spec)

    last_err: Exception | None = None
    for kwargs in candidates:
        try:
            prefix = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                **kwargs,
            )
            tail = str(prefix)[-64:]
            if "<think>" in tail and "</think>" not in tail:
                continue
            return str(prefix), kwargs
        except (TypeError, ValueError) as exc:
            last_err = exc
            continue

    raise RuntimeError(
        f"Failed to disable thinking cleanly for {model_spec.get('repo_id')} "
        f"with candidates {candidates}; last_err={last_err}"
    )


def prepare_verified_prompt_tokens(
    tokenizer: Any,
    rendered: RenderedPrompt,
    model_spec: Mapping[str, Any],
    *,
    max_prompt_tokens: int = 2048,
) -> tuple[VerifiedCodeTokens, dict[str, Any]]:
    """Build verified prompt token IDs and single-token option code IDs.

    For Qwen4 (`tokenizer_backend == "qwen4_tiktoken"`), calls `apply_chat_template(..., tokenize=True)`
    directly so protocol control tokens keep their authoritative IDs (per Qwen4 README-tokenizer.md)
    instead of re-tokenizing the rendered string.
    """
    prefix_text, used_kwargs = render_chat_prefix_no_thinking(
        tokenizer, rendered.user_prompt, model_spec
    )
    messages = [{"role": "user", "content": rendered.user_prompt}]

    def encode_fn(text: str) -> list[int]:
        return list(tokenizer.encode(text, add_special_tokens=False))

    if model_spec.get("tokenizer_backend") == "qwen4_tiktoken":
        raw_ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            **used_kwargs,
        )
        prefix_ids = list(raw_ids["input_ids"] if isinstance(raw_ids, Mapping) else raw_ids)
        if len(prefix_ids) > max_prompt_tokens:
            raise PieDecisionError(
                ErrorCode.PROMPT_TOO_LONG,
                f"Prompt length {len(prefix_ids)} exceeds max_prompt_tokens={max_prompt_tokens}",
                {"prompt_tokens": len(prefix_ids), "max_prompt_tokens": max_prompt_tokens},
            )
        code_to_token_id: dict[str, int] = {}
        token_ids_by_option: list[int] = []
        for code in rendered.codes_by_option:
            c_ids = encode_fn(code)
            if len(c_ids) != 1:
                raise PieDecisionError(
                    ErrorCode.TOKENIZATION_CODE_CONFLICT,
                    f"Qwen4 code {code!r} tokenized to {len(c_ids)} tokens: {c_ids}",
                )
            tok_id = c_ids[0]
            if tok_id in code_to_token_id.values():
                raise PieDecisionError(
                    ErrorCode.TOKENIZATION_CODE_CONFLICT,
                    f"Duplicate Qwen4 token ID {tok_id} for code {code!r}",
                )
            code_to_token_id[code] = tok_id
            token_ids_by_option.append(tok_id)
        return (
            VerifiedCodeTokens(
                prefix_ids=prefix_ids,
                code_to_token_id=code_to_token_id,
                token_ids_by_option=token_ids_by_option,
            ),
            used_kwargs,
        )

    verified = verify_option_code_tokens(
        prefix_text=prefix_text,
        codes_by_option=rendered.codes_by_option,
        encode_fn=encode_fn,
        max_prompt_tokens=max_prompt_tokens,
    )
    return verified, used_kwargs


def load_configs_in_container() -> tuple[dict[str, Any], dict[str, Any]]:
    """Load configs from /app/configs inside Modal containers or local repo root."""
    remote_dir = Path("/app/configs")
    if (remote_dir / "models.json").is_file():
        return (
            load_models_config(remote_dir / "models.json"),
            load_experiment_config(remote_dir / "experiment.json"),
        )
    return load_models_config(), load_experiment_config()


def peak_host_rss_mb() -> float:
    """Return process peak host RSS in MiB on Linux containers (0.0 on Windows)."""
    try:
        import resource

        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    except ImportError:
        return 0.0


def filter_supported_vllm_kwargs(
    vllm_kwargs: Mapping[str, Any],
    *,
    supported_params: Set[str] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Filter vLLM EngineArgs kwargs so unsupported optional CLI flags never break LLM()."""
    if supported_params is None:
        from vllm.engine.arg_utils import EngineArgs

        supported_params = set(inspect.signature(EngineArgs.__init__).parameters) | set(
            getattr(EngineArgs, "__dataclass_fields__", {})
        )

    cleaned: dict[str, Any] = {}
    dropped: list[str] = []
    for key, val in vllm_kwargs.items():
        if key in supported_params:
            cleaned[key] = val
        else:
            dropped.append(key)
    return cleaned, dropped


def init_vllm_llm(snapshot_path: Path, vllm_kwargs: Mapping[str, Any]) -> Any:
    """Initialize vLLM offline LLM with supported-kwarg filtering and text-only fallback."""
    from vllm import LLM

    kwargs, dropped = filter_supported_vllm_kwargs(vllm_kwargs)
    if dropped:
        print(f"[init_vllm_llm] Dropped unsupported vLLM EngineArgs kwargs: {dropped}")
    try:
        return LLM(model=str(snapshot_path), **kwargs)
    except TypeError as exc:
        if "language_model_only" in kwargs and "language_model_only" in str(exc):
            fallback = dict(kwargs)
            fallback.pop("language_model_only", None)
            fallback.setdefault("limit_mm_per_prompt", {"image": 0, "video": 0})
            return LLM(model=str(snapshot_path), **fallback)
        raise


def shutdown_vllm_llm(llm: Any) -> None:
    """Explicitly shut down vLLM V1/V0 engine processes and reclaim CUDA memory."""
    try:
        engine = getattr(llm, "llm_engine", None)
        engine_core = getattr(engine, "engine_core", None)
        if engine_core is not None and hasattr(engine_core, "shutdown"):
            engine_core.shutdown()
        model_executor = getattr(engine, "model_executor", None)
        if model_executor is not None and hasattr(model_executor, "shutdown"):
            model_executor.shutdown()
    except Exception:
        pass
    del llm
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def _from_pretrained_with_dtype(model_cls: Any, snapshot_path: Path, **kwargs: Any) -> Any:
    """Call from_pretrained using modern `dtype=` with fallback to legacy kwargs."""
    cleaned = dict(kwargs)
    for _ in range(3):
        try:
            return model_cls.from_pretrained(str(snapshot_path), **cleaned)
        except TypeError as exc:
            msg = str(exc)
            if "use_kernels" in cleaned and "use_kernels" in msg:
                cleaned.pop("use_kernels", None)
                continue
            if "dtype" in cleaned and "dtype" in msg:
                cleaned["torch_dtype"] = cleaned.pop("dtype")
                continue
            raise
    return model_cls.from_pretrained(str(snapshot_path), **cleaned)


def load_causal_lm_for_text(
    snapshot_path: Path,
    *,
    dtype: Any,
    trust_remote_code: bool = False,
    use_kernels: bool = False,
) -> Any:
    """Load text-only causal LM weights first (e.g. Qwen3_5ForCausalLM) without swallowing I/O errors."""
    hf_home = os.environ.get("HF_HOME", GPU_HF_HOME)
    os.makedirs(hf_home, exist_ok=True)

    cfg_path = snapshot_path / "config.json"
    model_type = ""
    if cfg_path.is_file():
        model_type = str(json.loads(cfg_path.read_text(encoding="utf-8")).get("model_type", ""))

    load_kwargs: dict[str, Any] = {
        "dtype": dtype,
        "device_map": "cuda",
        "trust_remote_code": trust_remote_code,
        "use_kernels": use_kernels,
    }

    if model_type == "qwen3_5":
        qwen35_cls = None
        try:
            from transformers import Qwen3_5ForCausalLM

            qwen35_cls = Qwen3_5ForCausalLM
        except ImportError:
            qwen35_cls = None
        if qwen35_cls is not None:
            return _from_pretrained_with_dtype(qwen35_cls, snapshot_path, **load_kwargs)

    from transformers import AutoModelForCausalLM

    try:
        return _from_pretrained_with_dtype(AutoModelForCausalLM, snapshot_path, **load_kwargs)
    except ValueError:
        from transformers import AutoModelForImageTextToText

        model = _from_pretrained_with_dtype(AutoModelForImageTextToText, snapshot_path, **load_kwargs)
        for name, param in model.named_parameters():
            if "vision" in name.lower() or "visual" in name.lower():
                param.requires_grad = False
        return model
