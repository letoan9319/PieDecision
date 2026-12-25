"""TDD tests for v1 pilot dataset suite (10k train, 1.2k dev, 600 cal_fit, 600 policy, 2.4k test_locked)."""

from __future__ import annotations

from collections import Counter

import pyarrow as pa

from piedecision.data import audit_split_leakage
from piedecision.dataset_v1 import (
    DEV_NOVEL_SCHEMA_FAMILIES,
    TEST_LOCKED_ONLY_SCHEMA_FAMILIES,
    build_v1_dataset_suite,
    decode_banking77_table,
)
from piedecision.fixtures import load_v0_fixtures


def test_decode_banking77_table_maps_integer_labels() -> None:
    import json

    hf_meta = {"info": {"features": {"label": {"names": ["activate_my_card", "card_swallowed"]}}}}
    schema = pa.schema(
        [("text", pa.string()), ("label", pa.int64())],
        metadata={b"huggingface": json.dumps(hf_meta).encode("utf-8")},
    )
    tbl = pa.Table.from_pylist([{"text": "ATM ate my card", "label": 1}], schema=schema)
    rows = decode_banking77_table(tbl)
    assert rows == [{"text": "ATM ate my card", "label": "card_swallowed"}]


def test_v1_dataset_suite_exact_counts_balances_and_zero_leakage() -> None:
    suite = build_v1_dataset_suite(seed=17, external_sources=None)

    assert set(suite.keys()) == {"train_pilot", "dev", "cal_fit", "policy", "test_locked"}

    expected_totals = {
        "train_pilot": (10_000, {"choice": 5500, "noul": 3000, "score": 1500}),
        "dev": (1_200, {"choice": 600, "noul": 400, "score": 200}),
        "cal_fit": (600, {"choice": 300, "noul": 200, "score": 100}),
        "policy": (600, {"choice": 300, "noul": 200, "score": 100}),
        "test_locked": (2_400, {"choice": 1200, "noul": 800, "score": 400}),
    }

    for split_name, (total_n, kind_counts) in expected_totals.items():
        samples = suite[split_name]
        assert len(samples) == total_n, f"{split_name} length mismatch"
        assert dict(Counter(s.question.type for s in samples)) == kind_counts
        # Strictly 50% VI / 50% EN overall and within every question kind
        for kind in ("choice", "noul", "score"):
            sub = [s for s in samples if s.question.type == kind]
            vi_n = sum(1 for s in sub if s.state_lang == "vi")
            en_n = sum(1 for s in sub if s.state_lang == "en")
            assert vi_n == en_n, f"{split_name}/{kind} VI={vi_n} != EN={en_n}"

    # train_pilot: exact 7,000 gold + 3,000 unlabeled (1500 choice / 1000 noul / 500 score)
    train = suite["train_pilot"]
    gold_train = [s for s in train if s.gold_id is not None]
    unl_train = [s for s in train if s.gold_id is None]
    assert len(gold_train) == 7_000
    assert len(unl_train) == 3_000
    assert dict(Counter(s.question.type for s in unl_train)) == {
        "choice": 1500,
        "noul": 1000,
        "score": 500,
    }
    # Minimum 20 distinct schema families in pilot
    train_families = {s.schema_family for s in train}
    all_families = {s.schema_family for sp in suite.values() for s in sp}
    assert len(all_families) >= 20

    # All eval splits are 100% gold-labeled
    for eval_split in ("dev", "cal_fit", "policy", "test_locked"):
        assert all(s.gold_id is not None for s in suite[eval_split])

    # dev has exact 50% novel schema families (unseen in train_pilot)
    dev_novel = [s for s in suite["dev"] if s.schema_family not in train_families]
    assert len(dev_novel) == 600
    assert all(s.schema_family in DEV_NOVEL_SCHEMA_FAMILIES for s in dev_novel)

    # test_locked has exact 3 x 800 slices (400 VI / 400 EN each)
    test_slices = Counter(s.metadata.get("test_slice") for s in suite["test_locked"])
    assert dict(test_slices) == {
        "seen_schema_new_ctx": 800,
        "novel_schema_seen_domain": 800,
        "novel_domain_and_schema": 800,
    }
    for sl_name in test_slices:
        sl_items = [s for s in suite["test_locked"] if s.metadata.get("test_slice") == sl_name]
        assert sum(1 for s in sl_items if s.state_lang == "vi") == 400
        assert sum(1 for s in sl_items if s.state_lang == "en") == 400

    # Strict zero leakage across ALL splits including 32 fixtures
    heldout_from_train = DEV_NOVEL_SCHEMA_FAMILIES | TEST_LOCKED_ONLY_SCHEMA_FAMILIES
    combined = (
        load_v0_fixtures()
        + suite["train_pilot"]
        + suite["dev"]
        + suite["cal_fit"]
        + suite["policy"]
        + suite["test_locked"]
    )
    report = audit_split_leakage(
        combined,
        heldout_schema_families=heldout_from_train,
        raise_on_error=True,
    )
    assert report.ok is True

    # Also verify test_locked-only schema families NEVER appear in dev, cal_fit, or policy
    non_test_families = {
        s.schema_family
        for sp in ("train_pilot", "dev", "cal_fit", "policy")
        for s in suite[sp]
    }
    assert non_test_families.isdisjoint(TEST_LOCKED_ONLY_SCHEMA_FAMILIES)
