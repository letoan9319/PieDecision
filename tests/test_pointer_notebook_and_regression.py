"""TDD tests for v2-Pointer Colab L4 Stage-A notebook and pack registration."""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "PieDecision_v2_Colab_L4_Pointer.ipynb"
TPU_NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "PieDecision_v2_Colab_TPU_Pointer.ipynb"
PUBLISH_NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "PieDecision_v2_Colab_Publish_HF.ipynb"
BUILD_PACKS_PATH = REPO_ROOT / "scripts" / "build_colab_packs.py"


def _joined_cell_source(nb: dict) -> str:
    parts: list[str] = []
    for cell in nb["cells"]:
        src = cell.get("source", "")
        if isinstance(src, list):
            parts.append("".join(src))
        else:
            parts.append(str(src))
    return "\n".join(parts)


def test_v2_colab_l4_notebook_structure_and_stage_a_gates() -> None:
    assert NOTEBOOK_PATH.is_file(), f"Missing notebook: {NOTEBOOK_PATH}"
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))

    assert nb.get("nbformat") == 4
    assert isinstance(nb.get("nbformat_minor"), int) and nb["nbformat_minor"] >= 5
    cells = nb.get("cells")
    assert isinstance(cells, list) and len(cells) >= 6

    for idx, cell in enumerate(cells):
        assert cell.get("cell_type") in {"markdown", "code"}, f"cell {idx} bad type"
        assert "metadata" in cell and "source" in cell, f"cell {idx} missing keys"
        if cell["cell_type"] == "code":
            assert "execution_count" in cell and "outputs" in cell

    text = _joined_cell_source(nb)

    required_tokens = [
        "train_pointer_v2.py",
        "eval_pointer_v2.py",
        "serve_systemone.py",
        "/healthz",
        "--backend pointer",
        "--max-prompt-tokens",
        "--max-batch-tokens",
        "16384",
        "jevbench check",
        "Qwen/Qwen3.5-0.8B",
        "train_full_b2_plus_pure10k.jsonl",
        "--base-model",
        "--train-mode",
        "--gradient-checkpointing",
        "--merge-bf16-dir",
        "--resume",
        "--jevbench-suite jevbench-240",
        # Stage-A Go/No-Go gate thresholds
        "77.55",
        "79.0",
        "84.0",
        "45.0",
        "76.5",
        "0.21",
        # PieDecision-0.8B-v1.3 baselines
        "72.55",
        "69.58",
        "44.73",
        "75.57",
        "0.2362",
    ]
    for token in required_tokens:
        assert token in text, f"Notebook missing required token: {token!r}"

    # Verify CLI flags match real script parsers (no stale --student flag on train_pointer_v2.py)
    assert "--student" not in text
    assert "train_pointer_v2.py" in text

    # Verify health check uses /healthz (never bare /health) and Cell 0 guards stale v1.3 ZIPs
    assert "/health'" not in text and '/health"' not in text
    assert re.search(r"/health(?![a-zA-Z0-9_])", text) is None
    assert "(WORKDIR / 'scripts' / 'train_pointer_v2.py').is_file()" in text
    assert "preserving data/" in text

    # Verify clean Qwen3.5-2B Causal Pure-Pointer defaults (p2-v1, LoRA r=32, pure10k 18k soft teachers)
    v2_2b_tokens = [
        "BASE_MODEL = 'Qwen/Qwen3.5-2B'",
        "DATASET_VARIANT = 'pure10k'",
        "PROMPT_VERSION = 'p2-v1'",
        "BIDIRECTIONAL_FULL_ATTENTION = False",
        "DETACH_UNSUPERVISED_PAIR_ANCHOR = True",
        "TRAIN_MODE = 'lora'",
        "LORA_R = 32",
        "NUM_FUSION_LAYERS = 1",
        "CROSS_OPTION_GATE_INIT = 0.1",
        "LAMBDA_PAIR = 0.35",
        "LAMBDA_PAIR_TV = 0.0",
        "GOLD_LABEL_SMOOTHING = 0.0",
        "GATE_WRONG_TEACHER = False",
        "EVAL_BATCH_SIZE = 24",
        "GRADIENT_CHECKPOINTING = True",
        "PYTORCH_CUDA_ALLOC_CONF",
        "MAX_MICRO_BATCH_TOKENS = 6144",
        "--max-micro-batch-tokens",
        "--no-bidirectional-full-attention",
        "--detach-unsupervised-pair-anchor",
        "--lambda-pair-tv",
        "--cal-fit-jsonl",
        "--auto-calibrate",
        "EPOCHS = 3",
        "v2_pointer_",
        "BASELINES_4B_V13",
        "--prompt-version",
        "--lora-r",
        "--lora-alpha",
        "--num-fusion-layers",
        "--layer-fusion-stride",
        "--cross-option-layers",
        "--cross-option-heads",
        "--cross-option-gate-init",
        "--lambda-ptr-aux",
        "--gold-label-smoothing",
        "--no-gate-wrong-teacher",
        "--phase2-warmup-ratio",
        "jevbench-240.json.gz",
        "by_type",
        "by_kind",
        "head_diagnostics",
    ]
    for token in v2_2b_tokens:
        assert token in text, f"Notebook missing v2 2B Causal Pure-Pointer token: {token!r}"

    # Verify all Python statements in code cells (excluding Colab `!` shell lines) parse cleanly
    import ast

    for idx, cell in enumerate(cells):
        if cell.get("cell_type") != "code":
            continue
        raw_src = "".join(cell["source"]) if isinstance(cell["source"], list) else str(cell["source"])
        py_lines: list[str] = []
        in_shell_cont = False
        for line in raw_src.splitlines():
            stripped = line.lstrip()
            if in_shell_cont:
                in_shell_cont = line.rstrip().endswith("\\")
                continue
            if stripped.startswith("!"):
                in_shell_cont = line.rstrip().endswith("\\")
                continue
            py_lines.append(line)
        ast.parse("\n".join(py_lines), filename=f"cell_{idx}.py")


def test_build_colab_packs_registers_v2_notebook() -> None:
    src = BUILD_PACKS_PATH.read_text(encoding="utf-8")
    assert "PieDecision_v2_Colab_L4_Pointer.ipynb" in src

    m = re.search(
        r"l4_pure10k_entries\s*:\s*list\[tuple\[Path,\s*str\]\]\s*=\s*\[(.*?)\]",
        src,
        flags=re.DOTALL,
    )
    assert m is not None, "Could not locate l4_pure10k_entries in build_colab_packs.py"
    block = m.group(1)
    assert "PieDecision_Colab_L4_Train_Students.ipynb" in block
    assert "PieDecision_v2_Colab_L4_Pointer.ipynb" in block
    assert "PieDecision_v2_Colab_TPU_Pointer.ipynb" in block
    assert "PieDecision_v2_Colab_Publish_HF.ipynb" in block


def test_v2_colab_tpu_notebook_structure_tpu_flags_and_ast() -> None:
    import ast

    assert TPU_NOTEBOOK_PATH.is_file(), f"Missing TPU notebook: {TPU_NOTEBOOK_PATH}"
    nb = json.loads(TPU_NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    assert nb.get("metadata", {}).get("accelerator") == "TPU"
    cells = nb.get("cells")
    assert isinstance(cells, list) and len(cells) >= 6

    text = _joined_cell_source(nb)
    required_tpu_tokens = [
        "TORCH_TPU_DEFER_AND_FUSE",
        "XLA_PERSISTENT_CACHE_PATH",
        "--upgrade-strategy only-if-needed",
        "detect_accelerator('tpu')",
        "TPU_PROFILE = 'v5e_2b'",
        "'v6e_2b_fast'",
        "'v5e_0_8b'",
        "'v6e_0_8b_fast'",
        "'v6e_4b'",
        "Qwen/Qwen3.5-2B",
        "Qwen/Qwen3.5-0.8B",
        "Qwen/Qwen3.5-4B",
        "DATASET_VARIANT = 'pure10k'",
        "PROMPT_VERSION = 'p2-v1'",
        "BIDIRECTIONAL_FULL_ATTENTION = False",
        "DETACH_UNSUPERVISED_PAIR_ANCHOR = True",
        "BASELINES_4B_V13",
        "--no-bidirectional-full-attention",
        "--detach-unsupervised-pair-anchor",
        "--lambda-pair-tv",
        "--cal-fit-jsonl",
        "--auto-calibrate",
        "build_v2_dataset.py",
        "train_pointer_v2.py",
        "eval_pointer_v2.py",
        "serve_systemone.py",
        "--device tpu",
        "--tpu-static-shapes",
        "--tpu-seq-buckets",
        "--tpu-k-buckets",
        "--max-micro-batch-tokens",
        "--backend pointer",
        "/healthz",
        "jevbench check",
        "77.55",
        "84.0",
        "45.0",
        "76.5",
        "0.21",
    ]
    for token in required_tpu_tokens:
        assert token in text, f"TPU notebook missing required token: {token!r}"

    # Must NOT pip-install CUDA-only packages on TPU runtime!
    for line in text.splitlines():
        if line.lstrip().startswith("!pip install"):
            for cuda_pkg in ("bitsandbytes", "fla-core", "flash-linear-attention", "causal_conv1d"):
                assert cuda_pkg not in line, f"TPU pip install must not include CUDA-only {cuda_pkg!r}"

    # Verify all Python code cells parse cleanly
    for idx, cell in enumerate(cells):
        if cell.get("cell_type") != "code":
            continue
        raw_src = "".join(cell["source"]) if isinstance(cell["source"], list) else str(cell["source"])
        py_lines: list[str] = []
        in_shell_cont = False
        for line in raw_src.splitlines():
            stripped = line.lstrip()
            if in_shell_cont:
                in_shell_cont = line.rstrip().endswith("\\")
                continue
            if stripped.startswith("!"):
                in_shell_cont = line.rstrip().endswith("\\")
                continue
            py_lines.append(line)
        ast.parse("\n".join(py_lines), filename=f"tpu_cell_{idx}.py")


def test_v2_colab_publish_hf_notebook_is_standalone_and_train_notebooks_clean() -> None:
    import ast

    # Training notebooks must remain focused on train/eval/serve without publish_hf.py
    for train_nb_path in (NOTEBOOK_PATH, TPU_NOTEBOOK_PATH):
        train_text = _joined_cell_source(json.loads(train_nb_path.read_text(encoding="utf-8")))
        assert "publish_hf.py" not in train_text

    assert PUBLISH_NOTEBOOK_PATH.is_file(), f"Missing publish notebook: {PUBLISH_NOTEBOOK_PATH}"
    nb = json.loads(PUBLISH_NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    assert "accelerator" not in nb.get("metadata", {})
    cells = nb.get("cells")
    assert isinstance(cells, list) and len(cells) >= 6

    text = _joined_cell_source(nb)
    for token in (
        "scripts/publish_hf.py",
        "letoan9319/PieDecision-2-2B",
        "TIER = 'v2_2b'",
        "RUN_TAG = 'v2_pointer_qwen3_5_2b_pure10k_lora'",
        "--dry-run",
        "HF_TOKEN",
        "list_repo_files",
    ):
        assert token in text, f"Publish notebook missing token: {token!r}"

    for idx, cell in enumerate(cells):
        if cell.get("cell_type") != "code":
            continue
        raw_src = "".join(cell["source"]) if isinstance(cell["source"], list) else str(cell["source"])
        ast.parse(raw_src, filename=f"publish_cell_{idx}.py")


