"""Offline TDD tests for template-free PieDecision v2_3_clean dataset cleaner (dataset_v2.py)."""

from __future__ import annotations

import math

from piedecision.distill import build_coupled_pair_specs
from piedecision.schema import (
    ChoiceOption,
    ChoiceQuestion,
    DecisionSample,
    NoulQuestion,
    ScoreLevel,
    ScoreQuestion,
)


def _make_synthetic_public_sources() -> object:
    from piedecision.dataset_v2 import V2PublicGoldSources

    boolq = [
        {
            "question": f"does rule {i} apply to region {i % 3}",
            "answer": (i % 2 == 0),
            "passage": f"Policy excerpt {i}. " + ("Regional compliance applies broadly. " * 12),
        }
        for i in range(40)
    ]
    anli = [
        {
            "uid": f"anli-{i}",
            "premise": f"Context sentence {i}. Detailed operational fact number {i} is documented here.",
            "hypothesis": f"Claim {i} follows strictly from the operational context.",
            "label": i % 3,
            "reason": "",
        }
        for i in range(60)
    ]
    multirc = [
        {
            "paragraph": f"Paragraph {i}. " + ("Diplomacy and logistics continued overnight. " * 15),
            "question": f"What occurred during phase {i}?",
            "answer": f"Candidate answer {i}",
            "idx": {"paragraph": i, "question": 0, "answer": 0},
            "label": i % 2,
        }
        for i in range(40)
    ]
    race = [
        {
            "example_id": f"high{i}.txt",
            "article": f"Article {i}. " + ("Students discussed astronomy and science projects. " * 18),
            "answer": "ABCD"[i % 4],
            "question": f"What is the main topic of article {i}?",
            "options": ["sports", "science", "music", "cooking"],
        }
        for i in range(40)
    ]
    helpsteer2 = [
        {
            "prompt": f"Explain concept {i} clearly with constraints.",
            "response": f"Detailed answer {i}. " + ("Here is a structured explanation with examples. " * 16),
            "helpfulness": i % 5,
            "correctness": (i + 1) % 5,
            "coherence": (i + 2) % 5,
            "complexity": (i + 3) % 5,
            "verbosity": (i + 4) % 5,
        }
        for i in range(50)
    ]
    return V2PublicGoldSources(
        boolq_train=boolq,
        anli_train=anli,
        multirc_train=multirc,
        race_train=race,
        helpsteer2_train=helpsteer2,
        provenance={"synthetic": True},
    )


def _make_base_pure10k_with_clones_and_mismatches() -> tuple[list[DecisionSample], dict[str, list[float]]]:
    samples = [
        # Two identical rule template clones (only ID differs) -> deduplicated to 1!
        DecisionSample(
            sample_id="rule-clone-1",
            group_id="g-rc1",
            split="train_pilot",
            schema_family="seen_noul_sla_breached",
            schema_id="seen_noul_sla_breached-vi",
            state_lang="vi",
            question_lang="vi",
            option_lang="vi",
            state={"record_id": "REC-1001", "facts": {"open_hours": 5.5, "sla_hours": 8.0}},
            question=NoulQuestion(instructions="Vi phạm SLA chưa?"),
            gold_id="false",
            gold_source="rule",
        ),
        DecisionSample(
            sample_id="rule-clone-2",
            group_id="g-rc2",
            split="train_pilot",
            schema_family="seen_noul_sla_breached",
            schema_id="seen_noul_sla_breached-vi",
            state_lang="vi",
            question_lang="vi",
            option_lang="vi",
            state={"record_id": "REC-9999", "facts": {"open_hours": 5.5, "sla_hours": 8.0}},
            question=NoulQuestion(instructions="Vi phạm SLA chưa?"),
            gold_id="false",
            gold_source="rule",
        ),
        # Orphan pair pointing to dropped clone-2 -> must be dropped cleanly
        DecisionSample(
            sample_id="rule-clone-2-neg",
            group_id="g-rc2",
            split="train_pilot",
            schema_family="seen_noul_sla_breached",
            schema_id="seen_noul_sla_breached-vi-neg",
            state_lang="vi",
            question_lang="vi",
            option_lang="vi",
            state={"record_id": "REC-9999", "facts": {"open_hours": 5.5, "sla_hours": 8.0}},
            question=NoulQuestion(instructions="Không vi phạm SLA?"),
            gold_id="true",
            gold_source="rule_b2_neg",
            metadata={
                "b2_pair": {
                    "base_sample_id": "rule-clone-2",
                    "pair_kind": "marginal_event",
                    "event_mask": [False, True],
                }
            },
        ),
        # Surviving real Choice + its marginal probe -> probe becomes probe_only (gold_id=None)
        DecisionSample(
            sample_id="real-choice-0",
            group_id="g-c0",
            split="train_pilot",
            schema_family="massive_intent_play",
            schema_id="massive_intent_play-en",
            state_lang="en",
            question_lang="en",
            option_lang="en",
            state={"utterance": "play jazz on spotify"},
            question=ChoiceQuestion(
                instructions="Choose intent.",
                options=[
                    ChoiceOption(id="play_music", description="Play music"),
                    ChoiceOption(id="play_game", description="Play game"),
                    ChoiceOption(id="stop", description="Stop playback"),
                ],
            ),
            gold_id="play_music",
            gold_source="massive_gold",
        ),
        DecisionSample(
            sample_id="real-choice-0-ind",
            group_id="g-c0",
            split="train_pilot",
            schema_family="massive_intent_play",
            schema_id="massive_intent_play-en-ind",
            state_lang="en",
            question_lang="en",
            option_lang="en",
            state={"utterance": "play jazz on spotify"},
            question=NoulQuestion(instructions="Is play_music the intended action?"),
            gold_id="true",
            gold_source="massive_gold_b2_choice_indicator",
            metadata={
                "b2_pair": {
                    "base_sample_id": "real-choice-0",
                    "pair_kind": "marginal_event",
                    "event_mask": [True, False, False],
                }
            },
        ),
        # Severely ambiguous subjective score (gold=0, teacher=3 -> |t-g|=3 >= 2) -> dropped!
        DecisionSample(
            sample_id="sst5-severe-mismatch",
            group_id="g-sst-bad",
            split="train_pilot",
            schema_family="v12_sst5_criticism_5",
            schema_id="v12_sst5_criticism_5-en",
            state_lang="en",
            question_lang="en",
            option_lang="en",
            state={"review_excerpt": "an ambiguous movie remark"},
            question=ScoreQuestion(
                instructions="Rate criticism.",
                levels=[ScoreLevel(value=v, description=f"L{v}") for v in range(5)],
            ),
            gold_id="0",
            gold_source="sst5_gold",
        ),
    ]
    teachers = {
        # Wrong teacher on rule-clone-1 (predicts true != false) -> must be stripped!
        "rule-clone-1": [math.log(0.75), math.log(0.25)],
        # Correct teacher on real-choice-0 (predicts play_music == gold) -> embedded inline!
        "real-choice-0": [math.log(0.80), math.log(0.15), math.log(0.05)],
        # Severe 3-level mismatch on subjective sst5 -> row dropped!
        "sst5-severe-mismatch": [math.log(0.05), math.log(0.05), math.log(0.10), math.log(0.70), math.log(0.10)],
    }
    return samples, teachers


def test_build_v2_3_clean_dataset_direct_cleaning_no_templates_and_leakage_audit() -> None:
    from piedecision.dataset_v2 import build_v2_3_clean_dataset

    sources = _make_synthetic_public_sources()
    base_samples, teacher_map = _make_base_pure10k_with_clones_and_mismatches()

    excluded = [
        DecisionSample(
            sample_id="dev-leak-1",
            group_id="dev-leak-g1",
            split="dev",
            schema_family="dev_fam",
            schema_id="dev_fam-en",
            state_lang="en",
            question_lang="en",
            option_lang="en",
            state=sources.boolq_train[0]["passage"],  # type: ignore[attr-defined]
            question=NoulQuestion(instructions="Should be excluded?"),
            gold_id="true",
            gold_source="dev",
        )
    ]

    rows, manifest = build_v2_3_clean_dataset(
        base_samples=base_samples,
        teacher_logp_map=teacher_map,
        sources=sources,  # type: ignore[arg-type]
        excluded_samples=excluded,
        seed=42,
        n_boolq=20,
        n_anli_noul=20,
        n_anli_choice=15,
        n_multirc=20,
        n_race=20,
        n_helpsteer2=25,
        n_opt_subset_iia=12,
        n_opt_score_merge=10,
    )

    by_id = {s.sample_id: s for s in rows}
    assert len(by_id) == len(rows)
    assert manifest["template_free"] is True
    assert manifest["leakage_check"]["passed"] is True

    # 1. Template clone deduplicated, orphan pair dropped, severe score mismatch dropped
    assert "rule-clone-1" in by_id
    assert "rule-clone-2" not in by_id
    assert "rule-clone-2-neg" not in by_id
    assert "sst5-severe-mismatch" not in by_id
    assert manifest["cleaning_stats"]["dropped_template_clones"] == 1
    assert manifest["cleaning_stats"]["dropped_orphan_pairs"] == 1
    assert manifest["cleaning_stats"]["dropped_severe_score_mismatch"] == 1

    # 2. Wrong teacher directly stripped inline; correct teacher embedded inline
    assert by_id["rule-clone-1"].metadata.get("teacher_dropped") is True
    assert "teacher_logp" not in by_id["rule-clone-1"].metadata
    assert isinstance(by_id["real-choice-0"].metadata.get("teacher_logp"), list)

    # 3. Marginal probe converted to label-free probe_only (gold_id=None, no hard binary CE)
    probe = by_id["real-choice-0-ind"]
    assert probe.gold_id is None
    assert probe.metadata["b2_pair"]["probe_only"] is True
    assert probe.metadata["teacher_dropped"] is True

    # 4. ZERO programmatic template rows anywhere
    assert not any(s.schema_family.startswith("v2_prog_") for s in rows)

    # 5. All 5 real public gold sources + template-free option transforms present & valid
    gold_sources = {s.gold_source for s in rows}
    for req_src in ("boolq_gold", "anli_gold", "multirc_gold", "race_gold", "helpsteer2_gold"):
        assert req_src in gold_sources

    rel_fams: set[str] = set()
    for s in rows:
        b2m = (s.metadata or {}).get("b2_pair")
        if not isinstance(b2m, dict):
            continue
        base_id = str(b2m["base_sample_id"])
        assert base_id in by_id
        specs = build_coupled_pair_specs([by_id[base_id], s], {base_id: 0, s.sample_id: 1})
        assert len(specs) == 1
        rel_fams.add(str(b2m.get("relation_family", b2m["pair_kind"])))
    assert "pairwise_iia" in rel_fams or "remove_option_iia" in rel_fams
    assert "score_granularity" in rel_fams


def test_build_v2_4_focused_dataset_drops_anli_boolq_multirc_race_and_keeps_helpsteer2() -> None:
    from piedecision.dataset_v2 import build_v2_4_focused_dataset

    sources = _make_synthetic_public_sources()
    base_samples, teacher_map = _make_base_pure10k_with_clones_and_mismatches()
    rows, manifest = build_v2_4_focused_dataset(
        base_samples=base_samples,
        teacher_logp_map=teacher_map,
        sources=sources,  # type: ignore[arg-type]
        seed=204,
        n_helpsteer2=25,
        n_opt_score_merge=10,
    )
    assert manifest["dataset"] == "v2_4_focused"
    assert manifest["template_free"] is True
    gold_sources = {s.gold_source for s in rows}
    assert "helpsteer2_gold" in gold_sources
    for dropped in ("boolq_gold", "anli_gold", "multirc_gold", "race_gold"):
        assert dropped not in gold_sources
    assert manifest["counts_by_component"]["helpsteer2_score"] == 25
    assert manifest["counts_by_component"]["template_free_opt_transforms"] == 10

