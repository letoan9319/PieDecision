"""TDD tests for v1 pilot dataset suite (10k train, 1.2k dev, 600 cal_fit, 600 policy, 2.4k test_locked)."""

from __future__ import annotations

from collections import Counter

import pyarrow as pa

from piedecision.data import audit_split_leakage
from piedecision.dataset_v1 import (
    DEV_NOVEL_SCHEMA_FAMILIES,
    TEST_LOCKED_ONLY_SCHEMA_FAMILIES,
    ExternalDataSources,
    build_v1_1_dataset_suite,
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


def test_v1_dataset_suite_deduplicates_external_utterances_across_splits() -> None:
    """Duplicate utterances across raw HF MASSIVE/SIB-200 splits must never leak across v1 splits."""
    seen_scenarios = ("alarm", "audio", "calendar", "weather")
    dev_nov_scenarios = ("cooking", "recommendation", "news")
    test_nov_scenarios = ("takeaway", "social", "lists")
    sib_cats = (
        "science/technology",
        "travel",
        "politics",
        "sports",
        "health",
        "entertainment",
        "geography",
    )

    def _mk_massive(prefix: str, n: int, scenarios: tuple[str, ...], dup_prefix: bool) -> tuple[list[dict], list[dict]]:
        vi_rows, en_rows = [], []
        for i in range(n):
            sc = scenarios[i % len(scenarios)]
            intent = f"{sc}_intent_{i % 3}"
            # Inject intentional identical text across train/val/test for the first 30 rows
            if dup_prefix and i < 30:
                vi_utt = f"tắt đèn số {i}"
                en_utt = f"stop alarm {i}"
            else:
                vi_utt = f"câu lệnh {prefix} số {i} thuộc {sc}"
                en_utt = f"utterance {prefix} number {i} for {sc}"
            vi_rows.append({"id": f"{prefix}-{i}", "locale": "vi-VN", "scenario": sc, "intent": intent, "utt": vi_utt})
            en_rows.append({"id": f"{prefix}-{i}", "locale": "en-US", "scenario": sc, "intent": intent, "utt": en_utt})
        return vi_rows, en_rows

    def _mk_sib(prefix: str, n: int) -> tuple[list[dict], list[dict]]:
        vi_rows, en_rows = [], []
        for i in range(n):
            cat = sib_cats[i % len(sib_cats)]
            vi_rows.append({"index_id": i, "category": cat, "text": f"Bài báo {prefix} #{i} về {cat}."})
            en_rows.append({"index_id": i, "category": cat, "text": f"Article {prefix} #{i} about {cat}."})
        return vi_rows, en_rows

    m_tr_vi, m_tr_en = _mk_massive("tr", 4600, seen_scenarios, dup_prefix=True)
    m_va_s_vi, m_va_s_en = _mk_massive("va_s", 300, seen_scenarios, dup_prefix=True)
    m_va_n_vi, m_va_n_en = _mk_massive("va_n", 150, dev_nov_scenarios, dup_prefix=False)
    m_te_s_vi, m_te_s_en = _mk_massive("te_s", 300, seen_scenarios, dup_prefix=True)
    m_te_n_vi, m_te_n_en = _mk_massive("te_n", 150, test_nov_scenarios, dup_prefix=False)

    s_tr_vi, s_tr_en = _mk_sib("str", 450)
    s_va_vi, s_va_en = _mk_sib("sva", 80)
    s_te_vi, s_te_en = _mk_sib("ste", 120)

    b_tr = [{"text": f"Banking query train {i}", "label": f"card_issue_{i % 12}"} for i in range(1500)]
    b_te = [{"text": f"Banking query test {i}", "label": f"card_issue_{i % 12}"} for i in range(200)]

    sources = ExternalDataSources(
        massive_train_vi=m_tr_vi,
        massive_train_en=m_tr_en,
        massive_val_vi=m_va_s_vi + m_va_n_vi,
        massive_val_en=m_va_s_en + m_va_n_en,
        massive_test_vi=m_te_s_vi + m_te_n_vi,
        massive_test_en=m_te_s_en + m_te_n_en,
        sib200_train_vi=s_tr_vi,
        sib200_train_en=s_tr_en,
        sib200_val_vi=s_va_vi,
        sib200_val_en=s_va_en,
        sib200_test_vi=s_te_vi,
        sib200_test_en=s_te_en,
        banking77_train=b_tr,
        banking77_test=b_te,
        provenance={"synthetic_test": True},
    )

    suite = build_v1_dataset_suite(seed=17, external_sources=sources)
    assert len(suite["train_pilot"]) == 10_000
    assert len(suite["dev"]) == 1_200
    assert len(suite["cal_fit"]) == 600
    assert len(suite["policy"]) == 600
    assert len(suite["test_locked"]) == 2_400


def test_v1_1_dataset_suite_upgrades_noul_diversity_while_freezing_eval_splits() -> None:
    """v1.1 expands train_pilot gold Noul to 3,000 across >=14 families while keeping eval splits identical to v1."""
    v1 = build_v1_dataset_suite(seed=17, external_sources=None)
    v1_1 = build_v1_1_dataset_suite(seed=17, external_sources=None)

    # All evaluation splits MUST remain byte-for-byte identical to v1!
    for split_name in ("dev", "cal_fit", "policy", "test_locked"):
        assert [s.model_dump() for s in v1_1[split_name]] == [s.model_dump() for s in v1[split_name]]

    train = v1_1["train_pilot"]
    assert len(train) == 8_000
    assert all(s.gold_id is not None for s in train)
    assert dict(Counter(s.question.type for s in train)) == {
        "choice": 4000,
        "noul": 3000,
        "score": 1000,
    }
    for kind in ("choice", "noul", "score"):
        sub = [s for s in train if s.question.type == kind]
        assert sum(1 for s in sub if s.state_lang == "vi") == sum(1 for s in sub if s.state_lang == "en")

    noul_train = [s for s in train if s.question.type == "noul"]
    noul_families = {s.schema_family for s in noul_train}
    assert len(noul_families) >= 14
    assert sum(1 for s in noul_train if s.gold_id == "true") == 1500
    assert sum(1 for s in noul_train if s.gold_id == "false") == 1500

    # Zero leakage with heldout dev & test_locked families + fixtures
    heldout = DEV_NOVEL_SCHEMA_FAMILIES | TEST_LOCKED_ONLY_SCHEMA_FAMILIES
    assert noul_families.isdisjoint(heldout)
    report = audit_split_leakage(
        load_v0_fixtures()
        + v1_1["train_pilot"]
        + v1_1["dev"]
        + v1_1["cal_fit"]
        + v1_1["policy"]
        + v1_1["test_locked"],
        heldout_schema_families=heldout,
        raise_on_error=True,
    )
    assert report.ok is True
