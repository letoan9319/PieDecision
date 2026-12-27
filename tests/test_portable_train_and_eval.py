"""TDD tests for token-budgeted eval batching and best_adapter merge resolution."""

from __future__ import annotations

from pathlib import Path

import pytest


def test_plan_token_budgeted_batches_respects_token_and_size_caps() -> None:
    from scripts.eval_portable import plan_token_budgeted_batches

    # Mix of short (120..240), medium (600..900), and very long (1900..2100, 9500) prompts
    lengths = [2000, 120, 180, 1950, 2100, 150, 800, 850, 200, 220, 240, 1900, 9500, 130]
    batches = plan_token_budgeted_batches(lengths, max_batch_size=4, max_batch_tokens=4096)

    # 1. Exact bijection over all prompt indices
    flat = [idx for batch in batches for idx in batch]
    assert sorted(flat) == list(range(len(lengths)))

    # 2. Every batch respects max_batch_size and max_batch_tokens (unless single oversized item)
    for batch in batches:
        assert 1 <= len(batch) <= 4
        max_len = max(lengths[i] for i in batch)
        if len(batch) > 1:
            assert len(batch) * max_len <= 4096

    # 3. Oversized 9500-token item is isolated into a batch of size 1
    oversized_idx = lengths.index(9500)
    oversized_batch = [b for b in batches if oversized_idx in b][0]
    assert oversized_batch == [oversized_idx]

    # 4. Long ~2000-token items get capped to <=2 items per batch under 4096 budget
    long_indices = {i for i, ln in enumerate(lengths) if 1900 <= ln <= 2100}
    for batch in batches:
        if any(i in long_indices for i in batch):
            assert len(batch) <= 2


def test_resolve_merge_adapter_dir_prefers_best_adapter_by_default(tmp_path: Path) -> None:
    from scripts.colab_train_student import resolve_merge_adapter_dir

    # When neither exists -> None (falls back to in-memory latest weights)
    assert resolve_merge_adapter_dir(tmp_path, merge_source="best") == (None, "in_memory_latest")

    # Create latest_adapter only
    latest = tmp_path / "latest_adapter"
    latest.mkdir()
    (latest / "adapter_model.safetensors").write_bytes(b"latest")
    assert resolve_merge_adapter_dir(tmp_path, merge_source="best") == (latest, "latest_adapter")

    # Create best_adapter -> must pick best_adapter when merge_source='best'
    best = tmp_path / "best_adapter"
    best.mkdir()
    (best / "adapter_model.safetensors").write_bytes(b"best")
    assert resolve_merge_adapter_dir(tmp_path, merge_source="best") == (best, "best_adapter")

    # Explicit merge_source='latest' picks latest_adapter
    assert resolve_merge_adapter_dir(tmp_path, merge_source="latest") == (latest, "latest_adapter")

    with pytest.raises(ValueError, match="merge_source"):
        resolve_merge_adapter_dir(tmp_path, merge_source="invalid")
