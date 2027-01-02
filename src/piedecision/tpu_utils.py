"""Unified TPU (`torch_tpu` / `torch_xla`), CUDA, and CPU accelerator & static-bucketing utilities.

Prioritizes Google/Meta's native TorchTPU (`torch_tpu`, preinstalled on Colab `v5e-1`/`v6e-1`),
with clean fallback to legacy PyTorch/XLA (`torch_xla`), CUDA, and CPU.
"""

from __future__ import annotations

import contextlib
import importlib
import math
import os
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

AcceleratorKind = Literal["torch_tpu", "torch_xla", "cuda", "cpu"]
AcceleratorPreference = Literal["auto", "tpu", "cuda", "cpu"]

# Every bucket is an exact multiple of 64 (Qwen3_5GatedDeltaNet chunk_size = 64) so XLA/StableHLO
# compiles only a handful of static graphs and `torch_chunk_gated_delta_rule` incurs zero pad waste.
DEFAULT_TPU_SEQ_BUCKETS: tuple[int, ...] = (256, 512, 1024, 2048, 4096, 8192, 16384)
DEFAULT_TPU_K_BUCKETS: tuple[int, ...] = (8, 16, 32, 64, 128)


@dataclass(frozen=True)
class AcceleratorRuntime:
    """Resolved execution runtime for training, evaluation, or serving."""

    kind: AcceleratorKind
    device: Any
    dtype: Any
    device_count: int
    hardware_name: str

    @property
    def is_tpu(self) -> bool:
        return self.kind in ("torch_tpu", "torch_xla")

    @property
    def is_cuda(self) -> bool:
        return self.kind == "cuda"

    @property
    def is_xla(self) -> bool:
        return self.kind == "torch_xla"


def _resolve_dtype_override(dtype_override: str, default_dtype: Any) -> Any:
    import torch

    flag = str(dtype_override or "auto").strip().lower()
    if flag == "auto":
        return default_dtype
    if flag == "bfloat16":
        return torch.bfloat16
    if flag == "float16":
        return torch.float16
    if flag == "float32":
        return torch.float32
    raise ValueError(f"Unsupported dtype override: {dtype_override!r}")


def _try_detect_torch_tpu() -> tuple[Any, int, str] | None:
    """Detect native TorchTPU (`torch_tpu`) backend if installed and TPU hardware is active."""
    import torch

    with contextlib.suppress(ImportError):
        importlib.import_module("torch_tpu")

    tpu_mod = getattr(torch, "tpu", None)
    if tpu_mod is not None:
        is_avail_fn = getattr(tpu_mod, "is_available", None)
        if callable(is_avail_fn):
            try:
                if bool(is_avail_fn()):
                    cnt_fn = getattr(tpu_mod, "device_count", None)
                    cnt = int(cnt_fn()) if callable(cnt_fn) else 1
                    name_fn = getattr(tpu_mod, "get_device_name", None)
                    hw_name = str(name_fn(0)) if callable(name_fn) else "Google Cloud TPU (torch_tpu)"
                    return torch.device("tpu"), max(1, cnt), hw_name
            except Exception:
                pass

    accel_mod = getattr(torch, "accelerator", None)
    if accel_mod is not None:
        try:
            if bool(accel_mod.is_available()):
                cur = accel_mod.current_accelerator()
                if cur is not None and str(cur.type).lower() == "tpu":
                    cnt = int(accel_mod.device_count()) if hasattr(accel_mod, "device_count") else 1
                    return torch.device("tpu"), max(1, cnt), "Google Cloud TPU (torch_tpu)"
        except Exception:
            pass
    return None


def _try_detect_torch_xla_tpu() -> tuple[Any, int, str] | None:
    """Detect legacy PyTorch/XLA (`torch_xla`) TPU device if present and backed by TPU hardware."""
    try:
        torch_xla = importlib.import_module("torch_xla")
        xm = importlib.import_module("torch_xla.core.xla_model")
    except ImportError:
        return None

    # Avoid falsely claiming a CPU-only XLA installation as TPU unless TPU runtime is active.
    pjrt = os.environ.get("PJRT_DEVICE", "").upper()
    has_tpu_env = bool(
        pjrt == "TPU"
        or os.environ.get("COLAB_TPU_ADDR")
        or os.environ.get("TPU_NAME")
        or os.environ.get("TPU_ACCELERATOR_TYPE")
    )
    runtime_mod = getattr(torch_xla, "runtime", None)
    if runtime_mod is not None and hasattr(runtime_mod, "device_type"):
        try:
            dev_type = str(runtime_mod.device_type() or "").upper()
            if dev_type == "TPU":
                has_tpu_env = True
            elif dev_type and dev_type != "TPU":
                return None
        except Exception:
            pass
    if not has_tpu_env:
        return None

    try:
        dev = torch_xla.device() if hasattr(torch_xla, "device") else xm.xla_device()
        cnt = int(xm.xrt_world_size()) if hasattr(xm, "xrt_world_size") else 1
        hw = os.environ.get("TPU_ACCELERATOR_TYPE", "Google Cloud TPU (torch_xla)")
        return dev, max(1, cnt), hw
    except Exception:
        return None


def detect_accelerator(
    prefer: AcceleratorPreference = "auto",
    *,
    dtype_override: str = "auto",
) -> AcceleratorRuntime:
    """Resolve the active accelerator runtime (`torch_tpu` -> `torch_xla` -> `cuda` -> `cpu`)."""
    import torch

    pref = str(prefer or "auto").strip().lower()
    if pref not in ("auto", "tpu", "cuda", "cpu"):
        raise ValueError(f"Unsupported device preference: {prefer!r}")

    if pref in ("auto", "tpu"):
        native_tpu = _try_detect_torch_tpu()
        if native_tpu is not None:
            dev, cnt, hw = native_tpu
            return AcceleratorRuntime(
                kind="torch_tpu",
                device=dev,
                dtype=_resolve_dtype_override(dtype_override, torch.bfloat16),
                device_count=cnt,
                hardware_name=hw,
            )
        xla_tpu = _try_detect_torch_xla_tpu()
        if xla_tpu is not None:
            dev, cnt, hw = xla_tpu
            return AcceleratorRuntime(
                kind="torch_xla",
                device=dev,
                dtype=_resolve_dtype_override(dtype_override, torch.bfloat16),
                device_count=cnt,
                hardware_name=hw,
            )
        if pref == "tpu":
            raise RuntimeError(
                "Requested --device tpu, but neither native TorchTPU (`torch_tpu`) nor "
                "PyTorch/XLA (`torch_xla` TPU) is available. In Google Colab, switch "
                "Runtime -> Change runtime type -> TPU (v5e-1 or v6e-1)."
            )

    if pref in ("auto", "cuda"):
        if torch.cuda.is_available():
            bf16_ok = bool(torch.cuda.is_bf16_supported())
            default_dt = torch.bfloat16 if bf16_ok else torch.float16
            try:
                hw_name = str(torch.cuda.get_device_name(0))
            except Exception:
                hw_name = "CUDA"
            try:
                dev_cnt = max(1, int(torch.cuda.device_count()))
            except Exception:
                dev_cnt = 1
            return AcceleratorRuntime(
                kind="cuda",
                device=torch.device("cuda"),
                dtype=_resolve_dtype_override(dtype_override, default_dt),
                device_count=dev_cnt,
                hardware_name=hw_name,
            )
        if pref == "cuda":
            raise RuntimeError("Requested --device cuda, but CUDA is not available.")

    return AcceleratorRuntime(
        kind="cpu",
        device=torch.device("cpu"),
        dtype=_resolve_dtype_override(dtype_override, torch.float32),
        device_count=1,
        hardware_name="CPU",
    )


def infer_runtime_kind(runtime_or_device: AcceleratorRuntime | Any) -> AcceleratorKind:
    """Infer AcceleratorKind from an AcceleratorRuntime or torch.device."""
    if isinstance(runtime_or_device, AcceleratorRuntime):
        return runtime_or_device.kind
    dev_type = str(getattr(runtime_or_device, "type", runtime_or_device) or "cpu").lower()
    if dev_type == "tpu":
        return "torch_tpu"
    if dev_type == "xla":
        return "torch_xla"
    if dev_type == "cuda":
        return "cuda"
    return "cpu"


def synchronize_accelerator(runtime_or_device: AcceleratorRuntime | Any) -> None:
    """Synchronize pending asynchronous ops on TPU (`torch_tpu`/`torch_xla`) or CUDA."""
    import torch

    kind = infer_runtime_kind(runtime_or_device)
    if kind == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif kind == "torch_tpu":
        tpu_mod = getattr(torch, "tpu", None)
        sync_fn = getattr(tpu_mod, "synchronize", None) if tpu_mod is not None else None
        if callable(sync_fn):
            sync_fn()
            return
        accel_mod = getattr(torch, "accelerator", None)
        acc_sync = getattr(accel_mod, "synchronize", None) if accel_mod is not None else None
        if callable(acc_sync):
            acc_sync()
    elif kind == "torch_xla":
        try:
            torch_xla = importlib.import_module("torch_xla")
            if hasattr(torch_xla, "sync"):
                torch_xla.sync()
                return
        except ImportError:
            pass
        try:
            xm = importlib.import_module("torch_xla.core.xla_model")
            xm.mark_step()
        except ImportError:
            pass


def mark_step_if_xla(runtime_or_device: AcceleratorRuntime | Any) -> None:
    """Flush lazy XLA graph on `torch_xla` (no-op on `torch_tpu`, CUDA, and CPU)."""
    if infer_runtime_kind(runtime_or_device) != "torch_xla":
        return
    synchronize_accelerator("xla")


def empty_accelerator_cache(runtime_or_device: AcceleratorRuntime | Any) -> None:
    """Release unused cached accelerator memory when supported by the backend."""
    import torch

    kind = infer_runtime_kind(runtime_or_device)
    if kind == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif kind == "torch_tpu":
        tpu_mod = getattr(torch, "tpu", None)
        empty_fn = getattr(tpu_mod, "empty_cache", None) if tpu_mod is not None else None
        if callable(empty_fn):
            empty_fn()


def seed_accelerator(seed: int, runtime_or_device: AcceleratorRuntime | Any) -> None:
    """Seed PyTorch RNG across CPU, CUDA, TorchTPU, or PyTorch/XLA."""
    import torch

    torch.manual_seed(seed)
    kind = infer_runtime_kind(runtime_or_device)
    if kind == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    elif kind == "torch_tpu":
        tpu_mod = getattr(torch, "tpu", None)
        seed_fn = getattr(tpu_mod, "manual_seed", None) if tpu_mod is not None else None
        if callable(seed_fn):
            seed_fn(seed)
    elif kind == "torch_xla":
        try:
            xm = importlib.import_module("torch_xla.core.xla_model")
            if hasattr(xm, "set_rng_state"):
                xm.set_rng_state(seed)
        except ImportError:
            pass


def is_oom_error(exc: BaseException) -> bool:
    """Return True if an exception represents GPU VRAM or TPU HBM out-of-memory exhaustion."""
    import torch

    if isinstance(exc, torch.OutOfMemoryError):
        return True
    cuda_oom = getattr(torch.cuda, "OutOfMemoryError", None)
    if cuda_oom is not None and isinstance(exc, cuda_oom):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        if "resource_exhausted" in msg or "out of memory" in msg or "hbm" in msg and "allocat" in msg:
            return True
    return False


def mark_cudagraph_step_begin(runtime_or_device: AcceleratorRuntime | Any) -> None:
    """Signal a new CUDA Graph step boundary before compiled CUDA inference (no-op elsewhere)."""
    if infer_runtime_kind(runtime_or_device) != "cuda":
        return
    import torch

    compiler_mod = getattr(torch, "compiler", None)
    mark_fn = (
        getattr(compiler_mod, "cudagraph_mark_step_begin", None)
        if compiler_mod is not None
        else None
    )
    if callable(mark_fn):
        mark_fn()


def maybe_compile_for_accelerator(
    model: Any,
    runtime_or_device: AcceleratorRuntime | Any,
    *,
    compile_mode: str = "default",
    dynamic: bool | None = None,
) -> Any:
    """Compile model with the appropriate accelerator backend (`tpu`, `openxla`, or CUDA inductor)."""
    import torch

    kind = infer_runtime_kind(runtime_or_device)
    try:
        if kind == "torch_tpu":
            return torch.compile(model, backend="tpu", dynamic=False)
        if kind == "torch_xla":
            return torch.compile(model, backend="openxla")
        compile_kwargs: dict[str, Any] = {}
        mode_clean = str(compile_mode or "default").strip()
        if kind == "cuda" and mode_clean and mode_clean != "default":
            compile_kwargs["mode"] = mode_clean
        if dynamic is not None:
            compile_kwargs["dynamic"] = bool(dynamic)
        return torch.compile(model, **compile_kwargs)
    except Exception as exc:
        warnings.warn(
            f"torch.compile failed for backend={kind!r} mode={compile_mode!r} ({exc}); "
            "falling back to eager/defer execution.",
            RuntimeWarning,
            stacklevel=2,
        )
        return model


def state_dict_to_cpu(obj: Any) -> Any:
    """Recursively move tensors in a state_dict (e.g. optimizer state) to CPU for portable checkpoints."""
    import torch

    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: state_dict_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [state_dict_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(state_dict_to_cpu(v) for v in obj)
    return obj


def parse_int_buckets(raw: str | Sequence[int]) -> tuple[int, ...]:
    """Parse comma-separated or sequence integer bucket sizes into a strictly increasing tuple."""
    vals: list[int]
    if isinstance(raw, str):
        vals = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
    else:
        vals = [int(x) for x in raw]
    if not vals or any(v <= 0 for v in vals):
        raise ValueError(f"Bucket sizes must be non-empty positive integers, got {raw!r}")
    return tuple(sorted(set(vals)))


def snap_to_bucket(
    value: int,
    buckets: Sequence[int],
    *,
    multiple_of: int = 64,
) -> int:
    """Snap `value` up to the smallest bucket >= value, else round up to `multiple_of`."""
    v = max(1, int(value))
    for b in buckets:
        if v <= int(b):
            return int(b)
    step = max(1, int(multiple_of))
    return int(math.ceil(v / step) * step)


def _static_batch_ladder(target_batch_size: int) -> tuple[int, ...]:
    """Build a small decreasing ladder of static batch sizes (e.g. 16 -> (1, 2, 4, 8, 16))."""
    b = max(1, int(target_batch_size))
    ladder = {1, b}
    cur = b
    while cur > 1:
        cur = max(1, cur // 2)
        ladder.add(cur)
    return tuple(sorted(ladder))


def compute_tpu_static_batch_shape(
    seq_lens: Sequence[int],
    ks: Sequence[int],
    *,
    seq_buckets: Sequence[int] = DEFAULT_TPU_SEQ_BUCKETS,
    k_buckets: Sequence[int] = DEFAULT_TPU_K_BUCKETS,
    target_batch_size: int = 0,
    max_batch_tokens: int = 0,
) -> tuple[int, int, int]:
    """Compute a static `(batch_size, seq_len, max_k)` triple to minimize XLA/TPU recompilations.

    - `seq_len` snaps to `seq_buckets` (multiples of 64 matching Qwen3.5 Gated DeltaNet chunks).
    - `max_k` snaps to `k_buckets` (e.g., 8 covers 100% of `v2_gold_plus` in 1 static shape).
    - `batch_size` snaps to a small power-of-two ladder capped by `target_batch_size` and
      `max_batch_tokens // seq_len`, never shrinking below `len(seq_lens)`.
    """
    if not seq_lens or len(seq_lens) != len(ks):
        raise ValueError("seq_lens and ks must be non-empty sequences of equal length")

    real_bsz = len(seq_lens)
    static_seq = snap_to_bucket(max(seq_lens), seq_buckets, multiple_of=64)
    static_k = snap_to_bucket(max(ks), k_buckets, multiple_of=8)

    if target_batch_size <= 0:
        return real_bsz, static_seq, static_k

    cap_b = int(target_batch_size)
    if max_batch_tokens > 0:
        token_cap_b = max(1, int(max_batch_tokens) // static_seq)
        cap_b = min(cap_b, token_cap_b)

    ladder = _static_batch_ladder(target_batch_size)
    # Snap up to the smallest ladder value >= max(real_bsz, cap_b) if real_bsz <= cap_b,
    # keeping all batches of a given sequence bucket at one fixed batch size!
    desired = max(real_bsz, cap_b)
    static_bsz = snap_to_bucket(desired, ladder, multiple_of=1)
    return static_bsz, static_seq, static_k


def compute_cuda_static_batch_shape(
    seq_lens: Sequence[int],
    ks: Sequence[int],
    *,
    seq_buckets: Sequence[int] = DEFAULT_TPU_SEQ_BUCKETS,
    k_buckets: Sequence[int] = DEFAULT_TPU_K_BUCKETS,
    target_batch_size: int = 16,
) -> tuple[int, int, int]:
    """Compute a low-latency CUDA Graph static `(B, T, K)` triple preserving `B=1` single requests.

    Unlike TPU padding (which pads small batches up to `cap_b`), CUDA Graph serving snaps
    `real_bsz` to the smallest power-of-two ladder entry `>= real_bsz` (e.g., 1->1, 2->2,
    3..4->4, 5..8->8) so single-question HTTP requests incur zero dummy-row compute while
    bounding the total number of captured CUDA Graphs per sequence bucket.
    """
    if not seq_lens or len(seq_lens) != len(ks):
        raise ValueError("seq_lens and ks must be non-empty sequences of equal length")

    real_bsz = len(seq_lens)
    static_seq = snap_to_bucket(max(seq_lens), seq_buckets, multiple_of=64)
    static_k = snap_to_bucket(max(ks), k_buckets, multiple_of=8)
    ladder = _static_batch_ladder(max(real_bsz, int(target_batch_size) if target_batch_size > 0 else real_bsz))
    static_bsz = snap_to_bucket(real_bsz, ladder, multiple_of=1)
    return static_bsz, static_seq, static_k
