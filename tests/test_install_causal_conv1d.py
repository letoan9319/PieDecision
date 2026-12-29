"""Tests for scripts/install_causal_conv1d.py and causal_conv1d verification."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest


def test_select_matching_release_wheel_matches_exact_cp313_cu12_abi() -> None:
    from scripts.install_causal_conv1d import RuntimeEnv, select_matching_release_wheel

    releases = [
        {
            "tag_name": "v1.7.0",
            "assets": [
                {
                    "name": "causal_conv1d-1.7.0+cu12torch2.10cxx11abiFALSE-cp313-cp313-linux_x86_64.whl",
                    "browser_download_url": "https://example.test/abiFALSE.whl",
                },
                {
                    "name": "causal_conv1d-1.7.0+cu12torch2.10cxx11abiTRUE-cp313-cp313-linux_x86_64.whl",
                    "browser_download_url": "https://example.test/abiTRUE.whl",
                },
                {
                    "name": "causal_conv1d-1.7.0+cu12torch2.9cxx11abiTRUE-cp313-cp313-linux_x86_64.whl",
                    "browser_download_url": "https://example.test/torch29.whl",
                },
                {
                    "name": "causal_conv1d-1.7.0+cu13torch2.10cxx11abiTRUE-cp313-cp313-linux_x86_64.whl",
                    "browser_download_url": "https://example.test/cu13.whl",
                },
            ],
        }
    ]
    env_ok = RuntimeEnv(
        py_tag="cp313",
        torch_mm="2.10",
        cuda_version="12.8",
        cuda_major="12",
        cxx11_abi="TRUE",
        arch="x86_64",
        cuda_arch="8.9",
    )
    match = select_matching_release_wheel(releases, env_ok)
    assert match is not None
    assert match.tag == "v1.7.0"
    assert match.url == "https://example.test/abiTRUE.whl"

    # Newer torch version with no prebuilt wheel must return None (triggering fallback build)
    env_newer = RuntimeEnv(
        py_tag="cp313",
        torch_mm="2.12",
        cuda_version="12.8",
        cuda_major="12",
        cxx11_abi="TRUE",
        arch="x86_64",
        cuda_arch="8.9",
    )
    assert select_matching_release_wheel(releases, env_newer) is None


def test_build_source_wheel_env_pins_single_gpu_arch_for_fast_colab_compile() -> None:
    from scripts.install_causal_conv1d import RuntimeEnv, build_source_wheel_env, env_cache_key

    env = RuntimeEnv(
        py_tag="cp313",
        torch_mm="2.12",
        cuda_version="12.8",
        cuda_major="12",
        cxx11_abi="TRUE",
        arch="x86_64",
        cuda_arch="8.9",
    )
    assert env_cache_key(env) == "cu12.8_torch2.12_abiTRUE_cp313_x86_64_sm89"

    build_env = build_source_wheel_env(env, base_env={"PATH": "/usr/bin"}, max_jobs=4)
    assert build_env["CAUSAL_CONV1D_FORCE_BUILD"] == "TRUE"
    assert build_env["TORCH_CUDA_ARCH_LIST"] == "8.9"
    assert build_env["MAX_JOBS"] == "4"
    assert build_env["PATH"] == "/usr/bin"


def test_install_causal_conv1d_uses_cached_wheel_before_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import install_causal_conv1d as mod

    env = mod.RuntimeEnv(
        py_tag="cp313",
        torch_mm="2.10",
        cuda_version="12.8",
        cuda_major="12",
        cxx11_abi="TRUE",
        arch="x86_64",
        cuda_arch="8.9",
    )
    cache_subdir = tmp_path / mod.env_cache_key(env)
    cache_subdir.mkdir(parents=True)
    cached_whl = cache_subdir / "causal_conv1d-1.7.0+cu12torch2.10cxx11abiTRUE-cp313-cp313-linux_x86_64.whl"
    cached_whl.write_bytes(b"fake-wheel")

    installed_paths: list[str] = []
    usable_state = {"ready": False}

    def _fake_usable() -> bool:
        return usable_state["ready"]

    def _fake_pip_install(target: str, **_kwargs: Any) -> bool:
        installed_paths.append(target)
        usable_state["ready"] = True
        return True

    def _fail_network(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Should not query GitHub releases when cached wheel succeeds")

    monkeypatch.setattr(mod, "is_causal_conv1d_usable", _fake_usable)
    monkeypatch.setattr(mod, "_pip_install_wheel", _fake_pip_install)
    monkeypatch.setattr(mod, "fetch_github_releases", _fail_network)

    result = mod.ensure_causal_conv1d(env=env, wheel_cache_dir=tmp_path, allow_source_build=False)
    assert result["installed"] is True
    assert result["method"] == "wheel_cache"
    assert installed_paths == [str(cached_whl)]


def test_verify_qwen35_kernels_rejects_broken_causal_conv1d_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from piedecision import distill

    orig_find_spec = importlib.util.find_spec
    orig_import = importlib.import_module

    def _fake_find_spec(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "causal_conv1d":
            return SimpleNamespace(name="causal_conv1d")
        return orig_find_spec(name, *args, **kwargs)

    def _fake_import_broken(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "causal_conv1d":
            raise ImportError("undefined symbol: _ZN3c10")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", _fake_find_spec)
    monkeypatch.setattr(importlib, "import_module", _fake_import_broken)
    assert distill.verify_qwen35_kernels()["causal_conv1d"] is False

    def _fake_import_ok(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "causal_conv1d":
            return SimpleNamespace(causal_conv1d_fn=lambda *a, **k: None)
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", _fake_import_ok)
    assert distill.verify_qwen35_kernels()["causal_conv1d"] is True
