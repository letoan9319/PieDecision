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


def test_compute_resume_plan_prevents_overtraining_and_supports_mid_epoch_resume() -> None:
    from scripts.colab_train_student import compute_resume_plan

    # Case 1: Completed run (step 506/506 at epoch 1) MUST skip training loop completely
    done = compute_resume_plan(
        {"epoch": 1, "global_step": 506, "best_nll": 0.35462},
        epochs=2,
        total_steps=506,
        steps_per_epoch=253,
    )
    assert done["already_finished"] is True
    assert done["start_epoch"] == 2
    assert done["skip_mbs_in_start_epoch"] == 0

    # Case 2: Mid-epoch checkpoint saves exact micro-batch offset so completed batches are skipped
    mid = compute_resume_plan(
        {
            "epoch": 1,
            "global_step": 353,
            "completed_mbs_in_epoch": 800,
            "epoch_finished": False,
            "best_nll": 0.35462,
        },
        epochs=2,
        total_steps=506,
        steps_per_epoch=253,
    )
    assert mid["already_finished"] is False
    assert mid["start_epoch"] == 1
    assert mid["skip_mbs_in_start_epoch"] == 800

    # Case 3: End of epoch 0 advances directly to epoch 1 with skip_mbs=0
    ep0_done = compute_resume_plan(
        {
            "epoch": 0,
            "global_step": 253,
            "completed_mbs_in_epoch": 2024,
            "epoch_finished": True,
            "best_nll": 0.369,
        },
        epochs=2,
        total_steps=506,
        steps_per_epoch=253,
    )
    assert ep0_done["already_finished"] is False
    assert ep0_done["start_epoch"] == 1
    assert ep0_done["skip_mbs_in_start_epoch"] == 0

    # Case 4: Legacy checkpoint at exact epoch boundary (no epoch_finished flag)
    legacy_ep0 = compute_resume_plan(
        {"epoch": 0, "global_step": 253, "best_nll": 0.369},
        epochs=2,
        total_steps=506,
        steps_per_epoch=253,
    )
    assert legacy_ep0["already_finished"] is False
    assert legacy_ep0["start_epoch"] == 1
    assert legacy_ep0["skip_mbs_in_start_epoch"] == 0


def test_verify_qwen35_kernels_reports_real_gated_delta_rule_availability() -> None:
    from piedecision.distill import verify_qwen35_kernels

    info = verify_qwen35_kernels()
    assert "causal_conv1d" in info
    assert "fla" in info
    assert "fla_gated_delta_rule" in info
    assert isinstance(info["fla_gated_delta_rule"], bool)
