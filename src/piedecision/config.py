"""Configuration loading helpers for configs/models.json and configs/experiment.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def repo_root() -> Path:
    """Locate the repository root containing configs/."""
    current = Path(__file__).resolve()
    for parent in (current.parent, *current.parents):
        if (parent / "configs" / "models.json").is_file():
            return parent
    return Path.cwd()


def load_models_config(path: Path | None = None) -> dict[str, Any]:
    target = path or (repo_root() / "configs" / "models.json")
    return json.loads(target.read_text(encoding="utf-8"))


def load_experiment_config(path: Path | None = None) -> dict[str, Any]:
    target = path or (repo_root() / "configs" / "experiment.json")
    return json.loads(target.read_text(encoding="utf-8"))
