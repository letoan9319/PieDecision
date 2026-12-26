"""TDD tests for PieDecision v1_3 (b2+) dataset builder, 7-family pairs, and leakage checks."""

from __future__ import annotations

from piedecision.dataset_v1_2 import V12ExternalSources
from piedecision.dataset_v1_3 import build_v1_3_dataset_suite
from piedecision.distill import derive_partner_teacher_logp, plan_paired_micro_batches
from piedecision.schema import (
    ChoiceOption,
    ChoiceQuestion,
    DecisionSample,
    NoulQuestion,
    ScoreLevel,
    ScoreQuestion,
)


def _mock_base_samples() -> tuple[list[DecisionSample], list[DecisionSample], list[DecisionSample]]:
    v1_gold: list[DecisionSample] = []
    for i in range(40):
        v1_gold.append(
            DecisionSample(
                sample_id=f"v1-c-{i}",
                group_id=f"v1-gc-{i}",
                split="train_pilot",
                schema_family="v1_choice",
                schema_id="v1-choice",
                state_lang="en",
                question_lang="en",
                option_lang="en",
                state={"msg": f"Choice case {i}"},
                question=ChoiceQuestion(
                    instructions="Pick category",
                    options=[ChoiceOption(id=f"o{j}", description=f"Option {j}") for j in range(5)],
                ),
                gold_id="o0",
                gold_source="v1",
            )
        )
    for i in range(25):
        v1_gold.append(
            DecisionSample(
                sample_id=f"v1-n-{i}",
                group_id=f"v1-gn-{i}",
                split="train_pilot",
                schema_family="v1_noul",
                schema_id="v1-noul",
                state_lang="vi",
                question_lang="vi",
                option_lang="en",
                state={"msg": f"Noul case {i}"},
                question=NoulQuestion(instructions=f"Điều kiện {i} có đúng không?"),
                gold_id="true" if i % 2 == 0 else "false",
                gold_source="v1",
            )
        )
    for i in range(25):
        v1_gold.append(
            DecisionSample(
                sample_id=f"v1-s-{i}",
                group_id=f"v1-gs-{i}",
                split="train_pilot",
                schema_family="v1_score",
                schema_id="v1-score",
                state_lang="en",
                question_lang="en",
                option_lang="en",
                state={"msg": f"Score case {i}"},
                question=ScoreQuestion(
                    instructions="Rate risk",
                    levels=[ScoreLevel(value=j, description=f"Level {j}") for j in range(5)],
                ),
                gold_id=str(i % 5),
                gold_source="v1",
            )
        )

    v12_new = [
        DecisionSample(
            sample_id=f"v12-s-{i}",
            group_id=f"v12-gs-{i}",
            split="train_pilot",
            schema_family="v12_score",
            schema_id="v12-score",
            state_lang="en",
            question_lang="en",
            option_lang="en",
            state=f"Existing v1.2 review text number {i}",
            question=ScoreQuestion(
                instructions="Rate quality",
                levels=[ScoreLevel(value=j, description=f"Q{j}") for j in range(4)],
            ),
            gold_id=str(i % 4),
            gold_source="v12",
        )
        for i in range(20)
    ]

    v1_cal = [
        DecisionSample(
            sample_id=f"cal-{i}",
            group_id=f"cal-g-{i}",
            split="cal_fit",
            schema_family="v1_cal",
            schema_id="v1-cal",
            state_lang="en",
            question_lang="en",
            option_lang="en",
            state={"cal": i},
            question=NoulQuestion(instructions="Cal check?"),
            gold_id="true",
            gold_source="v1",
        )
        for i in range(10)
    ]
    return v1_gold, v12_new, v1_cal


def _mock_sources() -> V12ExternalSources:
    return V12ExternalSources(
        sst5_train=[{"text": f"SST train movie critique #{i}", "label": i % 5} for i in range(40)],
        sst5_val=[{"text": f"SST val movie critique #{i}", "label": i % 5} for i in range(20)],
        stsb_train=[{"sentence1": f"Train A {i}", "sentence2": f"Train B {i}", "score": (i % 5) / 4.0} for i in range(40)],
        stsb_val=[{"sentence1": f"Val A {i}", "sentence2": f"Val B {i}", "score": (i % 5) / 4.0} for i in range(20)],
        yelp_train=[{"text": f"Unique restaurant review number {i} with detailed service notes.", "label": i % 5} for i in range(120)],
        mnli_train=[{"premise": f"MNLI train premise {i}", "hypothesis": f"MNLI train hyp {i}", "label": i % 3} for i in range(120)],
        mnli_val=[{"premise": f"MNLI val premise {i}", "hypothesis": f"MNLI val hyp {i}", "label": i % 3} for i in range(80)],
        provenance={"mock": True},
    )


def test_v1_3_suite_builds_all_4_pair_kinds_with_zero_orphans_and_zero_leakage() -> None:
    v1_gold, v12_new, v1_cal = _mock_base_samples()
    sources = _mock_sources()
    splits, manifest = build_v1_3_dataset_suite(
        v1_train_gold=v1_gold,
        v1_2_base_new=v12_new,
        v1_cal_fit=v1_cal,
        sources=sources,
        seed=131,
        n_new_score_mt=12,
        n_new_score_yelp=12,
        n_new_score_sst5=8,
        n_new_score_stsb=8,
        n_new_noul_mnli=12,
        n_new_noul_dialogue=12,
        n_new_choice_mnli=12,
        n_new_choice_policy=12,
        pair_counts={
            "option_permutation": 10,
            "option_closure": 10,
            "remove_option_iia": 8,
            "partition_merge": 10,
            "choice_bridge": 10,
            "score_bridge": 12,
            "noul_negation": 10,
        },
    )

    assert manifest["leakage_ok"] is True
    assert set(manifest["pair_kind_counts"].keys()) == {
        "marginal_event",
        "subset_renorm",
        "permutation_equivariant",
        "partition_merge",
    }

    # All new base samples are tagged for System-2 thinking marginals
    assert all(
        s.metadata.get("teacher_mode") == "thinking_marginal"
        for s in splits["train_base_v13_new"]
    )

    # 100% of coupled pairs pack into atomic micro-batches with zero orphans
    full = splits["train_full_b2_plus"]
    by_id = {s.sample_id: s for s in full}
    links = [
        (s.metadata["b2_pair"]["base_sample_id"], s.sample_id)
        for s in splits["train_pairs_v13"]
    ]
    assert len({a for a, _ in links}) == len(links)  # 100% unique base_sample_id

    batches = plan_paired_micro_batches([s.sample_id for s in full], links, micro_batch_size=8, seed=17)
    active = 0
    for b in batches:
        pos = set(b)
        for sid in b:
            b2 = (by_id[sid].metadata or {}).get("b2_pair")
            if isinstance(b2, dict) and b2["base_sample_id"] in pos:
                active += 1
    assert active == len(links)

    # Every partner's analytical teacher derivation must succeed cleanly
    for p in splits["train_pairs_v13"]:
        b2 = p.metadata["b2_pair"]
        base = by_id[b2["base_sample_id"]]
        ka = len(base.question.canonical_option_ids())
        kb = len(p.question.canonical_option_ids())
        dummy_base_lp = [-0.5 - 0.3 * i for i in range(ka)]
        derived = derive_partner_teacher_logp(
            dummy_base_lp,
            pair_kind=b2["pair_kind"],
            event_mask=b2.get("event_mask"),
            keep_indices=b2.get("keep_indices"),
            merge_groups=b2.get("merge_groups"),
        )
        assert len(derived) == kb


def test_build_pure_10k_b2_plus_split_keeps_only_labeled_bases_and_zero_orphans() -> None:
    from piedecision.dataset_v1_3 import build_pure_10k_b2_plus_split

    v1_gold, v12_new, v1_cal = _mock_base_samples()
    sources = _mock_sources()
    splits, _ = build_v1_3_dataset_suite(
        v1_train_gold=v1_gold,
        v1_2_base_new=v12_new,
        v1_cal_fit=v1_cal,
        sources=sources,
        seed=131,
        n_new_score_mt=12,
        n_new_score_yelp=12,
        n_new_score_sst5=8,
        n_new_score_stsb=8,
        n_new_noul_mnli=12,
        n_new_noul_dialogue=12,
        n_new_choice_mnli=12,
        n_new_choice_policy=12,
        pair_counts={
            "option_permutation": 10,
            "option_closure": 10,
            "remove_option_iia": 8,
            "partition_merge": 10,
            "choice_bridge": 10,
            "score_bridge": 12,
            "noul_negation": 10,
        },
    )

    reused_ids = {s.sample_id for s in splits["train_base_v13_reused_10k"]}
    pure_rows, stats = build_pure_10k_b2_plus_split(splits["train_full_b2_plus"], reused_ids)

    base_out = [s for s in pure_rows if "b2_pair" not in (s.metadata or {})]
    pair_out = [s for s in pure_rows if "b2_pair" in (s.metadata or {})]
    base_out_ids = {s.sample_id for s in base_out}

    assert base_out_ids == reused_ids
    assert all(p.metadata["b2_pair"]["base_sample_id"] in base_out_ids for p in pair_out)
    assert stats["base_count"] == len(reused_ids)
    assert stats["pair_count"] == len(pair_out)
    assert stats["total_count"] == len(pure_rows)
    assert set(stats["pair_kind_counts"].keys()) == {
        "marginal_event",
        "subset_renorm",
        "permutation_equivariant",
        "partition_merge",
    }
    assert "train_full_b2_plus_pure10k" in splits
    assert len(splits["train_full_b2_plus_pure10k"]) == len(pure_rows)
