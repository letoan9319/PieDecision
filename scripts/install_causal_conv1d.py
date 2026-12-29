"""Reliable multi-tier installer for `causal-conv1d` on Colab / Linux CUDA GPUs.

PyPI only publishes source tarballs (`.tar.gz`) for `causal-conv1d`, so
`pip install --only-binary=:all: causal-conv1d` always fails silently.
This installer resolves `causal-conv1d` in fast-to-fallback order and caches
downloaded/built wheels to Google Drive (via `--wheel-cache-dir`) so subsequent
Colab sessions install in ~1 second:

1. Return immediately if `causal_conv1d.causal_conv1d_fn` already imports cleanly.
2. Install a matching wheel from `--wheel-cache-dir/<env_key>/` if present.
3. Match an exact prebuilt wheel from `Dao-AILab/causal-conv1d` GitHub Releases
   for the active `(cuda_major, torch_mm, cxx11_abi, py_tag, arch)`.
4. Probe Astral's prebuilt CUDA wheel index (`https://wheels.astral.sh/simple/cu<XY>/`).
5. Build a single-architecture wheel from source (`TORCH_CUDA_ARCH_LIST=<gpu_arch>`,
   ~60–90s on L4 instead of 10+ min for all archs), save to `--wheel-cache-dir`,
   and install it cleanly without touching Colab's PyTorch/Triton installation.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GITHUB_RELEASES_API = "https://api.github.com/repos/Dao-AILab/causal-conv1d/releases?per_page=8"
GITHUB_REPO_GIT_URL = "git+https://github.com/Dao-AILab/causal-conv1d.git"


@dataclass(frozen=True)
class RuntimeEnv:
    """Detected Python / PyTorch / CUDA ABI signature for wheel matching."""

    py_tag: str  # e.g. "cp313"
    torch_mm: str  # e.g. "2.10"
    cuda_version: str  # e.g. "12.8"
    cuda_major: str  # e.g. "12"
    cxx11_abi: str  # "TRUE" or "FALSE"
    arch: str  # e.g. "x86_64" or "aarch64"
    cuda_arch: str  # e.g. "8.9" for NVIDIA L4, "" if no CUDA device


@dataclass(frozen=True)
class WheelCandidate:
    """One matching GitHub Release prebuilt wheel asset."""

    tag: str
    filename: str
    url: str


def detect_runtime_env() -> RuntimeEnv:
    """Inspect active Python, PyTorch, CUDA version, CXX11 ABI, and GPU arch."""
    import torch

    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    torch_base = str(torch.__version__).split("+", 1)[0]
    t_parts = torch_base.split(".")
    torch_mm = f"{t_parts[0]}.{t_parts[1]}" if len(t_parts) >= 2 else torch_base
    cuda_ver = str(torch.version.cuda or "")
    cuda_major = cuda_ver.split(".", 1)[0] if cuda_ver else ""
    abi_flag = bool(getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", True))
    cxx11_abi = "TRUE" if abi_flag else "FALSE"
    machine = platform.machine().lower()
    arch = "aarch64" if machine in ("aarch64", "arm64") else "x86_64"
    cuda_arch = ""
    if torch.cuda.is_available():
        maj, minor = torch.cuda.get_device_capability(0)
        cuda_arch = f"{maj}.{minor}"
    return RuntimeEnv(
        py_tag=py_tag,
        torch_mm=torch_mm,
        cuda_version=cuda_ver,
        cuda_major=cuda_major,
        cxx11_abi=cxx11_abi,
        arch=arch,
        cuda_arch=cuda_arch,
    )


def env_cache_key(env: RuntimeEnv) -> str:
    """Stable directory key isolating cached wheels by ABI and GPU compute capability."""
    sm_tag = f"sm{env.cuda_arch.replace('.', '')}" if env.cuda_arch else "cpu"
    cu_tag = f"cu{env.cuda_version}" if env.cuda_version else "nocuda"
    return f"{cu_tag}_torch{env.torch_mm}_abi{env.cxx11_abi}_{env.py_tag}_{env.arch}_{sm_tag}"


def is_causal_conv1d_usable() -> bool:
    """Return True iff `causal_conv1d` imports cleanly and exposes `causal_conv1d_fn`."""
    if importlib.util.find_spec("causal_conv1d") is None:
        return False
    # Check in a clean subprocess so newly installed extensions and ABI symbol errors
    # are detected accurately without stale sys.modules state.
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import causal_conv1d; assert hasattr(causal_conv1d, 'causal_conv1d_fn')",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return probe.returncode == 0


def select_matching_release_wheel(
    releases: Sequence[Mapping[str, Any]],
    env: RuntimeEnv,
) -> WheelCandidate | None:
    """Pick the newest Dao-AILab GitHub Release wheel matching exact ABI/CUDA/Python tags."""
    if not env.cuda_major:
        return None
    abi_marker = f"+cu{env.cuda_major}torch{env.torch_mm}cxx11abi{env.cxx11_abi}-"
    py_arch_suffix = f"-{env.py_tag}-{env.py_tag}-linux_{env.arch}.whl"

    for rel in releases:
        tag = str(rel.get("tag_name") or "")
        for asset in rel.get("assets") or []:
            name = str(asset.get("name") or "")
            url = str(asset.get("browser_download_url") or "")
            if (
                name.startswith("causal_conv1d-")
                and abi_marker in name
                and name.endswith(py_arch_suffix)
                and url
            ):
                return WheelCandidate(tag=tag, filename=name, url=url)
    return None


def fetch_github_releases(timeout_s: float = 15.0) -> list[dict[str, Any]]:
    """Fetch recent `Dao-AILab/causal-conv1d` releases metadata via stdlib urllib."""
    req = urllib.request.Request(
        GITHUB_RELEASES_API,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "PieDecision-causal-conv1d-installer",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
        data = json.loads(resp.read().decode("utf-8"))
    return data if isinstance(data, list) else []


def _download_file(url: str, dst: Path, timeout_s: float = 120.0) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "PieDecision-causal-conv1d-installer"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp, tmp.open("wb") as out_fh:  # noqa: S310
        shutil.copyfileobj(resp, out_fh)
    tmp.replace(dst)


def _pip_install_wheel(target: str, *, extra_args: Sequence[str] = ()) -> bool:
    cmd = [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall", *extra_args, target]
    proc = subprocess.run(cmd, check=False)
    return proc.returncode == 0


def build_source_wheel_env(
    env: RuntimeEnv,
    *,
    base_env: Mapping[str, str] | None = None,
    max_jobs: int = 4,
) -> dict[str, str]:
    """Construct environment variables for fast single-GPU-arch source builds."""
    out = dict(os.environ if base_env is None else base_env)
    out["CAUSAL_CONV1D_FORCE_BUILD"] = "TRUE"
    out["MAX_JOBS"] = str(max(1, int(max_jobs)))
    if env.cuda_arch:
        out["TORCH_CUDA_ARCH_LIST"] = env.cuda_arch
    return out


def _build_source_wheel(env: RuntimeEnv, wheel_dir: Path, *, max_jobs: int = 4) -> Path | None:
    wheel_dir.mkdir(parents=True, exist_ok=True)
    build_env = build_source_wheel_env(env, max_jobs=max_jobs)
    for source in (GITHUB_REPO_GIT_URL, "causal-conv1d"):
        with tempfile.TemporaryDirectory(prefix="c1d_wheel_") as tmp_dir:
            cmd = [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                "--no-deps",
                "--no-build-isolation",
                "--wheel-dir",
                tmp_dir,
                source,
            ]
            print(
                f"[install_causal_conv1d] Building single-arch wheel ({env.cuda_arch or 'default'}) "
                f"from {source} (cached to {wheel_dir})...",
                flush=True,
            )
            proc = subprocess.run(cmd, env=build_env, check=False)
            if proc.returncode != 0:
                continue
            built = sorted(Path(tmp_dir).glob("causal_conv1d-*.whl"))
            if built:
                dst = wheel_dir / built[0].name
                shutil.copy2(built[0], dst)
                return dst
    return None


def ensure_causal_conv1d(
    *,
    env: RuntimeEnv | None = None,
    wheel_cache_dir: Path | None = None,
    allow_source_build: bool = True,
    max_jobs: int = 4,
) -> dict[str, Any]:
    """Ensure a working CUDA `causal_conv1d` extension is installed, returning status telemetry."""
    if is_causal_conv1d_usable():
        return {"installed": True, "method": "already_installed"}

    rt = env or detect_runtime_env()
    if not rt.cuda_major:
        return {"installed": False, "method": "skipped_no_cuda", "env": rt.__dict__}

    cache_subdir = (wheel_cache_dir / env_cache_key(rt)) if wheel_cache_dir is not None else None

    # 1. Cached wheel on Drive / local disk (~1s)
    if cache_subdir is not None and cache_subdir.is_dir():
        for whl in sorted(cache_subdir.glob("causal_conv1d-*.whl"), reverse=True):
            print(f"[install_causal_conv1d] Trying cached wheel: {whl}", flush=True)
            if _pip_install_wheel(str(whl)) and is_causal_conv1d_usable():
                return {"installed": True, "method": "wheel_cache", "wheel": str(whl)}
            print(f"[install_causal_conv1d] Cached wheel failed import check: {whl}", flush=True)

    # 2. Official Dao-AILab GitHub Releases prebuilt wheel (~3s)
    try:
        releases = fetch_github_releases()
        cand = select_matching_release_wheel(releases, rt)
        if cand is not None:
            print(f"[install_causal_conv1d] Found GitHub release wheel {cand.tag}: {cand.filename}", flush=True)
            dl_dir = cache_subdir if cache_subdir is not None else Path(tempfile.mkdtemp(prefix="c1d_dl_"))
            whl_path = dl_dir / cand.filename
            _download_file(cand.url, whl_path)
            if _pip_install_wheel(str(whl_path)) and is_causal_conv1d_usable():
                return {
                    "installed": True,
                    "method": "github_release_wheel",
                    "tag": cand.tag,
                    "wheel": str(whl_path),
                }
            whl_path.unlink(missing_ok=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[install_causal_conv1d] GitHub release wheel lookup skipped: {exc}", flush=True)

    # 3. Astral prebuilt CUDA wheels index probe
    cu_nodot = rt.cuda_version.replace(".", "")
    if cu_nodot:
        astral_idx = f"https://wheels.astral.sh/simple/cu{cu_nodot}/"
        print(f"[install_causal_conv1d] Probing prebuilt wheel index: {astral_idx}", flush=True)
        if _pip_install_wheel(
            "causal-conv1d",
            extra_args=("--only-binary=:all:", "--index-url", astral_idx),
        ) and is_causal_conv1d_usable():
            return {"installed": True, "method": "astral_wheel_index", "index": astral_idx}

    # 4. Single-architecture source wheel build (cached to Drive for future sessions)
    if allow_source_build:
        build_dir = cache_subdir if cache_subdir is not None else Path(tempfile.mkdtemp(prefix="c1d_build_"))
        built_whl = _build_source_wheel(rt, build_dir, max_jobs=max_jobs)
        if built_whl is not None:
            if _pip_install_wheel(str(built_whl)) and is_causal_conv1d_usable():
                return {
                    "installed": True,
                    "method": "source_wheel_build",
                    "wheel": str(built_whl),
                }
            built_whl.unlink(missing_ok=True)

    return {"installed": False, "method": "fallback_pytorch", "env": rt.__dict__}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Install fast CUDA causal-conv1d with Drive wheel caching")
    p.add_argument(
        "--wheel-cache-dir",
        default="",
        help="Optional directory (e.g. Google Drive path) to cache downloaded/built wheels",
    )
    p.add_argument("--no-source-build", action="store_true", help="Skip source compilation fallback")
    p.add_argument("--max-jobs", type=int, default=4, help="Parallel nvcc build jobs for source fallback")
    p.add_argument(
        "--non-fatal",
        action="store_true",
        help="Exit 0 even if causal-conv1d cannot be installed (falls back to PyTorch conv1d)",
    )
    return p.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    cache_dir = Path(args.wheel_cache_dir) if args.wheel_cache_dir.strip() else None
    result = ensure_causal_conv1d(
        wheel_cache_dir=cache_dir,
        allow_source_build=not args.no_source_build,
        max_jobs=args.max_jobs,
    )
    print(f"[install_causal_conv1d] Result: {json.dumps(result)}", flush=True)
    if not result["installed"] and not args.non_fatal:
        sys.exit(1)


if __name__ == "__main__":
    main()
