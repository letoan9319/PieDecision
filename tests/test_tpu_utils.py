"""Unit tests for src/piedecision/tpu_utils.py (TorchTPU / XLA / CUDA / CPU & static bucketing)."""

from __future__ import annotations

import types
from typing import Any

import pytest
import torch

from piedecision import tpu_utils


def test_parse_and_snap_tpu_static_buckets() -> None:
    buckets = tpu_utils.parse_int_buckets("1024, 256, 512, 256")
    assert buckets == (256, 512, 1024)
    assert tpu_utils.snap_to_bucket(1, buckets) == 256
    assert tpu_utils.snap_to_bucket(256, buckets) == 256
    assert tpu_utils.snap_to_bucket(257, buckets) == 512
    assert tpu_utils.snap_to_bucket(950, buckets) == 1024
    # Overflow above max bucket rounds to multiple of 64 (Qwen3.5 chunk_size)
    assert tpu_utils.snap_to_bucket(1025, buckets, multiple_of=64) == 1088

    with pytest.raises(ValueError):
        tpu_utils.parse_int_buckets("")
    with pytest.raises(ValueError):
        tpu_utils.parse_int_buckets("0,-8")


def test_compute_tpu_static_batch_shape_minimizes_compiled_graphs() -> None:
    seq_buckets = (256, 512, 1024)
    k_buckets = (8, 16)

    # Short partial batch (11 rows, max len 190, K<=4) pads to static (16, 256, 8)
    assert tpu_utils.compute_tpu_static_batch_shape(
        [120] * 10 + [190],
        [2] * 10 + [4],
        seq_buckets=seq_buckets,
        k_buckets=k_buckets,
        target_batch_size=16,
        max_batch_tokens=8192,
    ) == (16, 256, 8)

    # Medium batch (16 rows, max len 480) -> (16, 512, 8)
    assert tpu_utils.compute_tpu_static_batch_shape(
        [480] * 16,
        [5] * 16,
        seq_buckets=seq_buckets,
        k_buckets=k_buckets,
        target_batch_size=16,
        max_batch_tokens=8192,
    ) == (16, 512, 8)

    # Long batch (6 rows, max len 950) with max_batch_tokens=8192 caps target B=8 -> (8, 1024, 8)
    assert tpu_utils.compute_tpu_static_batch_shape(
        [950] * 6,
        [3] * 6,
        seq_buckets=seq_buckets,
        k_buckets=k_buckets,
        target_batch_size=16,
        max_batch_tokens=8192,
    ) == (8, 1024, 8)

    # Oversized real batch (10 rows at 950) never shrinks below real_bsz -> snaps to 16
    assert tpu_utils.compute_tpu_static_batch_shape(
        [950] * 10,
        [3] * 10,
        seq_buckets=seq_buckets,
        k_buckets=k_buckets,
        target_batch_size=16,
        max_batch_tokens=8192,
    ) == (16, 1024, 8)


def test_detect_accelerator_prefers_torch_tpu_then_xla_then_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_tpu_dev = types.SimpleNamespace(type="tpu")
    monkeypatch.setattr(
        tpu_utils,
        "_try_detect_torch_tpu",
        lambda: (fake_tpu_dev, 1, "TPU v6e-1"),
    )
    monkeypatch.setattr(tpu_utils, "_try_detect_torch_xla_tpu", lambda: None)

    rt = tpu_utils.detect_accelerator("auto")
    assert rt.kind == "torch_tpu"
    assert rt.is_tpu is True
    assert rt.is_xla is False
    assert rt.dtype == torch.bfloat16
    assert rt.hardware_name == "TPU v6e-1"

    # Explicit dtype override respected
    rt_f32 = tpu_utils.detect_accelerator("tpu", dtype_override="float32")
    assert rt_f32.dtype == torch.float32

    # Fallback to torch_xla when torch_tpu absent
    fake_xla_dev = types.SimpleNamespace(type="xla")
    monkeypatch.setattr(tpu_utils, "_try_detect_torch_tpu", lambda: None)
    monkeypatch.setattr(
        tpu_utils,
        "_try_detect_torch_xla_tpu",
        lambda: (fake_xla_dev, 8, "v5e-8"),
    )
    rt_xla = tpu_utils.detect_accelerator("auto")
    assert rt_xla.kind == "torch_xla"
    assert rt_xla.is_tpu is True
    assert rt_xla.is_xla is True
    assert rt_xla.dtype == torch.bfloat16
    assert rt_xla.device_count == 8

    # Requesting TPU when none available raises clear actionable RuntimeError
    monkeypatch.setattr(tpu_utils, "_try_detect_torch_xla_tpu", lambda: None)
    with pytest.raises(RuntimeError, match="Requested --device tpu"):
        tpu_utils.detect_accelerator("tpu")

    # CPU forced explicitly
    rt_cpu = tpu_utils.detect_accelerator("cpu")
    assert rt_cpu.kind == "cpu"
    assert rt_cpu.is_tpu is False
    assert rt_cpu.dtype == torch.float32


def test_sync_oom_compile_and_state_dict_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    fake_tpu_ns = types.SimpleNamespace(
        synchronize=lambda: calls.append("tpu_sync"),
        empty_cache=lambda: calls.append("tpu_empty"),
        manual_seed=lambda s: calls.append(f"tpu_seed:{s}"),
    )
    monkeypatch.setattr(torch, "tpu", fake_tpu_ns, raising=False)

    rt_tpu = tpu_utils.AcceleratorRuntime(
        kind="torch_tpu",
        device=types.SimpleNamespace(type="tpu"),
        dtype=torch.bfloat16,
        device_count=1,
        hardware_name="TPU v5e-1",
    )
    tpu_utils.synchronize_accelerator(rt_tpu)
    tpu_utils.empty_accelerator_cache(rt_tpu)
    tpu_utils.seed_accelerator(42, rt_tpu)
    tpu_utils.mark_step_if_xla(rt_tpu)  # no-op for torch_tpu
    assert calls == ["tpu_sync", "tpu_empty", "tpu_seed:42"]

    # OOM detection recognizes both torch.OutOfMemoryError and TPU RESOURCE_EXHAUSTED
    assert tpu_utils.is_oom_error(RuntimeError("RESOURCE_EXHAUSTED: Out of memory in HBM")) is True
    assert tpu_utils.is_oom_error(RuntimeError("Some unrelated error")) is False

    # maybe_compile_for_accelerator requests backend="tpu", dynamic=False on torch_tpu
    compile_calls: list[dict[str, Any]] = []

    def _fake_compile(mod: Any, **kwargs: Any) -> Any:
        compile_calls.append(kwargs)
        return ("compiled", mod)

    monkeypatch.setattr(torch, "compile", _fake_compile)
    res = tpu_utils.maybe_compile_for_accelerator("dummy_model", rt_tpu)
    assert res == ("compiled", "dummy_model")
    assert compile_calls == [{"backend": "tpu", "dynamic": False}]

    # state_dict_to_cpu converts nested tensors cleanly
    nested = {"state": {0: {"exp_avg": torch.ones(2, 2), "step": 5}}, "arr": [torch.zeros(1)]}
    cpu_sd = tpu_utils.state_dict_to_cpu(nested)
    assert cpu_sd["state"][0]["exp_avg"].device.type == "cpu"
    assert cpu_sd["state"][0]["step"] == 5
    assert cpu_sd["arr"][0].device.type == "cpu"


def test_cuda_static_batch_shape_preserves_batch_one_and_snaps_ladder() -> None:
    seq_buckets = (256, 512, 1024)
    k_buckets = (8, 16)

    # Single request (B=1, 240 tok, K=4) MUST stay B=1 (never pad up to cap_b=16!)
    assert tpu_utils.compute_cuda_static_batch_shape(
        [240],
        [4],
        seq_buckets=seq_buckets,
        k_buckets=k_buckets,
        target_batch_size=16,
    ) == (1, 256, 8)

    # Multi-question batch (B=5, max len 250, K<=4) snaps to smallest power-of-2 >= 5 -> 8
    assert tpu_utils.compute_cuda_static_batch_shape(
        [200, 210, 220, 240, 250],
        [2, 4, 4, 2, 4],
        seq_buckets=seq_buckets,
        k_buckets=k_buckets,
        target_batch_size=16,
    ) == (8, 256, 8)

    # B=3 snaps to 4; K=12 snaps to 16; seq=300 snaps to 512
    assert tpu_utils.compute_cuda_static_batch_shape(
        [180, 290, 300],
        [4, 12, 6],
        seq_buckets=seq_buckets,
        k_buckets=k_buckets,
        target_batch_size=16,
    ) == (4, 512, 16)


def test_cuda_compile_mode_and_cudagraph_mark_step(monkeypatch: pytest.MonkeyPatch) -> None:
    compile_calls: list[dict[str, Any]] = []

    def _fake_compile(mod: Any, **kwargs: Any) -> Any:
        compile_calls.append(kwargs)
        return ("compiled", mod)

    monkeypatch.setattr(torch, "compile", _fake_compile)
    rt_cuda = tpu_utils.AcceleratorRuntime(
        kind="cuda",
        device=types.SimpleNamespace(type="cuda"),
        dtype=torch.bfloat16,
        device_count=1,
        hardware_name="NVIDIA L4",
    )

    res = tpu_utils.maybe_compile_for_accelerator(
        "dummy_model",
        rt_cuda,
        compile_mode="reduce-overhead",
        dynamic=False,
    )
    assert res == ("compiled", "dummy_model")
    assert compile_calls == [{"mode": "reduce-overhead", "dynamic": False}]

    # Default mode remains backward-compatible
    compile_calls.clear()
    tpu_utils.maybe_compile_for_accelerator("dummy_model", rt_cuda)
    assert compile_calls == [{}]

    # mark_cudagraph_step_begin invokes torch.compiler.cudagraph_mark_step_begin on CUDA only
    marks: list[str] = []
    fake_compiler = types.SimpleNamespace(cudagraph_mark_step_begin=lambda: marks.append("mark"))
    monkeypatch.setattr(torch, "compiler", fake_compiler, raising=False)
    tpu_utils.mark_cudagraph_step_begin(rt_cuda)
    tpu_utils.mark_cudagraph_step_begin(torch.device("cpu"))
    assert marks == ["mark"]
