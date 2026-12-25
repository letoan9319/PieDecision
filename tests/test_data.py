"""Tests for data pipeline, leakage auditing, 240-sample dev builder, and idempotent Parquet shards."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pytest

from piedecision.data import (
    DataLeakageError,
    audit_split_leakage,
    build_initial_dev_240,
    build_manifest,
    build_massive_choice_samples,
    decode_massive_parquet_table,
    is_shard_complete,
    load_dataset_jsonl,
    read_teacher_shard,
    save_dataset_jsonl,
    write_teacher_shard_atomic,
)
from piedecision.fixtures import load_v0_fixtures
from piedecision.schema import DecisionSample, NoulQuestion, TeacherLabelRow


def _make_noul(sample_id: str, group_id: str, split: str, family: str, text: str) -> DecisionSample:
    return DecisionSample(
        sample_id=sample_id,
        group_id=group_id,
        split=split,  # type: ignore[arg-type]
        schema_family=family,
        schema_id=f"{family}-v1",
        state_lang="en",
        question_lang="en",
        option_lang="en",
        state={"text": text},
        question=NoulQuestion(type="noul", instructions="Is the event confirmed?"),
        gold_id="true",
        gold_source="rule",
    )


def test_audit_split_leakage_catches_group_id_and_heldout_schema_family_and_duplicate_state() -> None:
    clean = [
        _make_noul("tr-1", "g-1", "train_pilot", "fam_train", "Order 100 shipped."),
        _make_noul("dv-1", "g-2", "dev", "fam_dev_new", "Order 200 refunded."),
    ]
    report = audit_split_leakage(clean, heldout_schema_families={"fam_dev_new"})
    assert report.ok is True

    # Group ID crosses train_pilot and dev
    leaked_group = [
        _make_noul("tr-1", "g-shared", "train_pilot", "fam_train", "Order 100 shipped."),
        _make_noul("dv-1", "g-shared", "dev", "fam_dev_new", "Different text for translation."),
    ]
    with pytest.raises(DataLeakageError, match="group_id"):
        audit_split_leakage(leaked_group, raise_on_error=True)

    # Held-out schema family leaks into train_pilot
    leaked_schema = [
        _make_noul("tr-1", "g-1", "train_pilot", "fam_dev_new", "Order 100 shipped."),
        _make_noul("dv-1", "g-2", "dev", "fam_dev_new", "Order 200 refunded."),
    ]
    with pytest.raises(DataLeakageError, match="schema_family"):
        audit_split_leakage(
            leaked_schema, heldout_schema_families={"fam_dev_new"}, raise_on_error=True
        )

    # Identical normalized state text crosses train_pilot and test_locked
    leaked_text = [
        _make_noul("tr-1", "g-1", "train_pilot", "fam_train", "Order  100   shipped!"),
        _make_noul("ts-1", "g-9", "test_locked", "fam_test_new", "order 100 shipped!"),
    ]
    with pytest.raises(DataLeakageError, match="state"):
        audit_split_leakage(leaked_text, raise_on_error=True)


def test_build_massive_choice_samples_preserves_slurp_group_id_and_hard_distractors() -> None:
    vi_records = [
        {"id": "10", "locale": "vi-VN", "utt": "đặt báo thức 7 giờ sáng", "intent": "alarm_set", "scenario": "alarm"},
        {"id": "11", "locale": "vi-VN", "utt": "hủy báo thức giúp tôi", "intent": "alarm_remove", "scenario": "alarm"},
        {"id": "12", "locale": "vi-VN", "utt": "thời tiết hà nội hôm nay thế nào", "intent": "weather_query", "scenario": "weather"},
        {"id": "13", "locale": "vi-VN", "utt": "mở nhạc trữ tình", "intent": "play_music", "scenario": "play"},
    ]
    en_records = [
        {"id": "10", "locale": "en-US", "utt": "set an alarm for 7 am", "intent": "alarm_set", "scenario": "alarm"},
        {"id": "11", "locale": "en-US", "utt": "remove my alarm please", "intent": "alarm_remove", "scenario": "alarm"},
        {"id": "12", "locale": "en-US", "utt": "what is the weather in hanoi", "intent": "weather_query", "scenario": "weather"},
        {"id": "13", "locale": "en-US", "utt": "play acoustic music", "intent": "play_music", "scenario": "play"},
    ]
    samples = build_massive_choice_samples(
        vi_records=vi_records,
        en_records=en_records,
        split="train_pilot",
        count_per_lang=2,
        seed=17,
        k_choices=(2, 3, 4),
    )
    assert len(samples) == 4
    vi_groups = {s.group_id for s in samples if s.state_lang == "vi"}
    en_groups = {s.group_id for s in samples if s.state_lang == "en"}
    # Parallel SLURP IDs map to matching group_ids so splitting by group keeps translations together
    assert vi_groups == en_groups
    for s in samples:
        assert s.question.type == "choice"
        assert s.gold_id in s.canonical_option_ids()


def test_build_initial_dev_240_matches_section_10_counts_and_is_leak_free(tmp_path: Path) -> None:
    dev_samples = build_initial_dev_240(seed=17)
    assert len(dev_samples) == 240

    choices = [s for s in dev_samples if s.question.type == "choice"]
    nouls = [s for s in dev_samples if s.question.type == "noul"]
    scores = [s for s in dev_samples if s.question.type == "score"]
    assert len(choices) == 120
    assert len(nouls) == 80
    assert len(scores) == 40

    for subset in (choices, nouls, scores):
        vi_n = sum(1 for s in subset if s.state_lang == "vi")
        en_n = sum(1 for s in subset if s.state_lang == "en")
        assert vi_n == en_n

    # Verify zero overlap with the 32 fixtures
    all_samples = load_v0_fixtures() + dev_samples
    report = audit_split_leakage(all_samples, raise_on_error=True)
    assert report.ok is True

    # Round-trip JSONL persistence + manifest
    jsonl_path = tmp_path / "dev_240.jsonl"
    save_dataset_jsonl(dev_samples, jsonl_path)
    reloaded = load_dataset_jsonl(jsonl_path)
    assert len(reloaded) == 240
    assert reloaded[0].sample_id == dev_samples[0].sample_id

    manifest = build_manifest(dev_samples, dataset_name="dev_240", source_notes="Session 1 dev")
    assert manifest["total_samples"] == 240
    assert manifest["counts_by_kind"] == {"choice": 120, "noul": 80, "score": 40}
    assert len(manifest["content_sha256"]) == 64


def test_atomic_parquet_teacher_shard_roundtrip_and_idempotent_resume(tmp_path: Path) -> None:
    rows = [
        TeacherLabelRow(
            sample_id="s-01",
            group_id="g-01",
            split="dev",
            schema_id="sch-1",
            kind="choice",
            option_ids=["pay", "ship", "other"],
            codes_by_option=["B", "A", "C"],
            logp_vocab=[-0.3285, -3.7297, -2.8824],
            valid_mass=0.80,
            gold_id="pay",
            gold_source="human",
            teacher_run_id="t38-01",
            permutation=0,
            prompt_hash="h1",
        ),
        TeacherLabelRow(
            sample_id="s-02",
            group_id="g-02",
            split="dev",
            schema_id="sch-2",
            kind="noul",
            option_ids=["true", "false"],
            codes_by_option=["A", "B"],
            logp_vocab=[-0.05, -3.02],
            valid_mass=0.99,
            gold_id="true",
            gold_source="rule",
            teacher_run_id="t38-01",
            permutation=0,
            prompt_hash="h2",
        ),
    ]
    shard_path = tmp_path / "shard_0000.parquet"
    cfg_hash = "cfg-sha256-xyz"

    assert is_shard_complete(shard_path, expected_count=2, expected_config_hash=cfg_hash) is False

    write_teacher_shard_atomic(rows, shard_path, config_hash=cfg_hash)
    assert is_shard_complete(shard_path, expected_count=2, expected_config_hash=cfg_hash) is True
    assert is_shard_complete(shard_path, expected_count=3, expected_config_hash=cfg_hash) is False
    assert is_shard_complete(shard_path, expected_count=2, expected_config_hash="other") is False

    loaded = read_teacher_shard(shard_path)
    assert len(loaded) == 2
    assert loaded[0].sample_id == "s-01"
    assert loaded[0].logp_vocab[0] == pytest.approx(-0.3285, abs=1e-4)

    # Corrupting parquet file invalidates manifest checksum
    shard_path.write_bytes(b"corrupted")
    assert is_shard_complete(shard_path, expected_count=2, expected_config_hash=cfg_hash) is False


def test_decode_massive_parquet_table_decodes_classlabel_indices() -> None:
    hf_meta = {
        "info": {
            "features": {
                "intent": {"names": ["datetime_query", "alarm_set"]},
                "scenario": {"names": ["datetime", "alarm"]},
            }
        }
    }
    schema = pa.schema(
        [
            ("id", pa.string()),
            ("locale", pa.string()),
            ("utt", pa.string()),
            ("intent", pa.int64()),
            ("scenario", pa.int64()),
        ],
        metadata={b"huggingface": json.dumps(hf_meta).encode("utf-8")},
    )
    table = pa.Table.from_pylist(
        [{"id": "1", "locale": "vi-VN", "utt": "đặt báo thức", "intent": 1, "scenario": 1}],
        schema=schema,
    )
    rows = decode_massive_parquet_table(table)
    assert rows[0]["intent"] == "alarm_set"
    assert rows[0]["scenario"] == "alarm"
