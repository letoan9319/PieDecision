"""TDD tests for PieDecision v1.2 dataset builder and coupled metamorphic partner generator."""

from __future__ import annotations

from piedecision.data import audit_split_leakage
from piedecision.dataset_v1_2 import (
    V12ExternalSources,
    build_v1_2_extension_suite,
    generate_metamorphic_partners,
)
from piedecision.schema import (
    ChoiceOption,
    ChoiceQuestion,
    DecisionSample,
    NoulQuestion,
    ScoreLevel,
    ScoreQuestion,
)


def _mock_v12_sources() -> V12ExternalSources:
    sst5_train = [
        {"text": f"Movie review train sample number {i} with nuance {i % 5}.", "label": i % 5}
        for i in range(60)
    ]
    sst5_val = [
        {"text": f"Movie review validation sample number {i} with tone {i % 5}.", "label": i % 5}
        for i in range(30)
    ]
    stsb_train = [
        {
            "sentence1": f"Train sentence alpha {i} describing event {i}.",
            "sentence2": f"Train sentence beta {i} summarizing topic {i}.",
            "score": (i % 5) / 4.0,
        }
        for i in range(60)
    ]
    stsb_val = [
        {
            "sentence1": f"Val sentence alpha {i} describing event {i}.",
            "sentence2": f"Val sentence beta {i} summarizing topic {i}.",
            "score": (i % 5) / 4.0,
        }
        for i in range(30)
    ]
    yelp_train = [
        {
            "text": f"Restaurant visit train {i}. The service and food quality level was {i % 5}.",
            "label": i % 5,
        }
        for i in range(90)
    ]
    mnli_train = [
        {
            "promptID": f"tr_{i}",
            "pairID": f"tr_{i}e",
            "premise": f"Train premise {i} states clear factual evidence about topic {i}.",
            "hypothesis": f"Train hypothesis {i} draws a conclusion about topic {i}.",
            "genre": "government",
            "label": i % 3,
        }
        for i in range(60)
    ]
    mnli_val = [
        {
            "promptID": f"va_{i}",
            "pairID": f"va_{i}e",
            "premise": f"Val premise {i} states factual context about item {i}.",
            "hypothesis": f"Val hypothesis {i} claims an outcome about item {i}.",
            "genre": "slate",
            "label": i % 3,
        }
        for i in range(30)
    ]
    return V12ExternalSources(
        sst5_train=sst5_train,
        sst5_val=sst5_val,
        stsb_train=stsb_train,
        stsb_val=stsb_val,
        yelp_train=yelp_train,
        mnli_train=mnli_train,
        mnli_val=mnli_val,
        provenance={"mock": True},
    )


def test_build_v1_2_extension_suite_has_diverse_score_scales_and_zero_leakage() -> None:
    suite = build_v1_2_extension_suite(
        _mock_v12_sources(),
        sst5_train_n=20,
        stsb_train_n=20,
        yelp_train_n=20,
        mnli_train_n=20,
        bilingual_prose_train_n=20,
        dev_ext_n=24,
        cal_ext_n=24,
        seed=17,
    )
    train_new = suite["train_base_new"]
    dev_ext = suite["dev_ext"]
    cal_ext = suite["cal_fit_ext"]

    assert len(train_new) == 100
    assert len(dev_ext) == 24
    assert len(cal_ext) == 24

    # Must include 3-, 4-, and 5-level qualitative Score scales and both plain-string and dict states
    score_ks = {len(s.question.levels) for s in train_new if s.question.type == "score"}
    assert 4 in score_ks and 5 in score_ks
    state_types = {type(s.state).__name__ for s in train_new}
    assert state_types == {"str", "dict"}

    # Zero cross-split leakage across train_base_new, dev_ext, cal_fit_ext
    report = audit_split_leakage(train_new + dev_ext + cal_ext, raise_on_error=True)
    assert report.ok


def test_generate_metamorphic_partners_covers_all_four_families_and_valid_masks() -> None:
    bases = [
        DecisionSample(
            sample_id="b-noul-1",
            group_id="g-noul-1",
            split="train_pilot",
            schema_family="mnli_noul",
            schema_id="mnli-noul-en",
            state_lang="en",
            question_lang="en",
            option_lang="en",
            state="The order arrived two days late.",
            question=NoulQuestion(instructions="Did the order arrive late?"),
            gold_id="true",
            gold_source="gold",
        ),
        DecisionSample(
            sample_id="b-choice-1",
            group_id="g-choice-1",
            split="train_pilot",
            schema_family="mnli_choice",
            schema_id="mnli-choice-en",
            state_lang="en",
            question_lang="en",
            option_lang="en",
            state="The customer requested a full refund for duplicate billing.",
            question=ChoiceQuestion(
                instructions="Which department should own this?",
                options=[
                    ChoiceOption(id="billing", description="Handles refunds and charges"),
                    ChoiceOption(id="shipping", description="Handles delivery issues"),
                    ChoiceOption(id="tech", description="Handles software bugs"),
                ],
            ),
            gold_id="billing",
            gold_source="gold",
        ),
        DecisionSample(
            sample_id="b-choice-2",
            group_id="g-choice-2",
            split="train_pilot",
            schema_family="mnli_choice",
            schema_id="mnli-choice-en",
            state_lang="en",
            question_lang="en",
            option_lang="en",
            state="The parcel tracking stopped updating five days ago.",
            question=ChoiceQuestion(
                instructions="Which department should own this?",
                options=[
                    ChoiceOption(id="billing", description="Handles refunds and charges"),
                    ChoiceOption(id="shipping", description="Handles delivery issues"),
                    ChoiceOption(id="tech", description="Handles software bugs"),
                ],
            ),
            gold_id="shipping",
            gold_source="gold",
        ),
        DecisionSample(
            sample_id="b-score-1",
            group_id="g-score-1",
            split="train_pilot",
            schema_family="yelp_score_4",
            schema_id="yelp-score-4-en",
            state_lang="en",
            question_lang="en",
            option_lang="en",
            state="The food was lukewarm and service took an hour.",
            question=ScoreQuestion(
                instructions="Rate customer dissatisfaction.",
                levels=[
                    ScoreLevel(value=0, description="Satisfied"),
                    ScoreLevel(value=1, description="Slightly unhappy"),
                    ScoreLevel(value=2, description="Clearly dissatisfied"),
                    ScoreLevel(value=3, description="Severely dissatisfied"),
                ],
            ),
            gold_id="2",
            gold_source="gold",
        ),
    ]
    partners = generate_metamorphic_partners(
        bases,
        n_noul_neg=1,
        n_choice_iia=1,
        n_choice_bridge=1,
        n_score_bridge=1,
        seed=17,
    )
    assert len(partners) == 4

    by_rel = {p.metadata["b2_pair"]["relation_family"]: p for p in partners}
    assert "noul_negation" in by_rel
    assert "choice_iia" in by_rel
    assert any(k in by_rel for k in ("choice_indicator", "choice_complement"))
    assert any(k in by_rel for k in ("score_cumulative", "score_complement"))

    # Negation flips gold_id and shares base group_id
    p_neg = by_rel["noul_negation"]
    assert p_neg.group_id == "g-noul-1"
    assert p_neg.gold_id == "false"
    assert p_neg.metadata["b2_pair"]["event_mask"] == [False, True]

    # Choice IIA drops 1 option (K=3 -> K=2) and preserves keep_indices alignment
    p_iia = by_rel["choice_iia"]
    assert p_iia.question.type == "choice"
    assert len(p_iia.question.options) == 2
    base_by_id = {b.sample_id: b for b in bases}
    iia_base = base_by_id[p_iia.metadata["b2_pair"]["base_sample_id"]]
    keep = p_iia.metadata["b2_pair"]["keep_indices"]
    assert len(keep) == 2
    assert [iia_base.question.options[i].id for i in keep] == [
        o.id for o in p_iia.question.options
    ]
