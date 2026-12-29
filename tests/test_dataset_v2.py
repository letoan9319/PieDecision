"""Offline TDD tests for PieDecision v2_gold_plus dataset builder (src/piedecision/dataset_v2.py)."""

from __future__ import annotations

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


def _make_base_pure10k_subset() -> list[DecisionSample]:
    return [
        DecisionSample(
            sample_id="p10k-c0",
            group_id="g-p10k-c0",
            split="train_pilot",
            schema_family="routing_base",
            schema_id="routing_base-en",
            state_lang="en",
            question_lang="en",
            option_lang="en",
            state={"ticket": "billing duplicate charge on invoice #101"},
            question=ChoiceQuestion(
                instructions="Choose route.",
                options=[
                    ChoiceOption(id="billing", description="Billing inquiries"),
                    ChoiceOption(id="shipping", description="Shipping delays"),
                    ChoiceOption(id="tech", description="Technical bugs"),
                ],
            ),
            gold_id="billing",
            gold_source="test",
        ),
        DecisionSample(
            sample_id="p10k-s0",
            group_id="g-p10k-s0",
            split="train_pilot",
            schema_family="severity_base",
            schema_id="severity_base-en",
            state_lang="en",
            question_lang="en",
            option_lang="en",
            state={"incident": "minor cosmetic glitch affecting one user"},
            question=ScoreQuestion(
                instructions="Rate severity.",
                levels=[
                    ScoreLevel(value=0, description="None"),
                    ScoreLevel(value=1, description="Low"),
                    ScoreLevel(value=2, description="Medium"),
                    ScoreLevel(value=3, description="High"),
                ],
            ),
            gold_id="1",
            gold_source="test",
        ),
        DecisionSample(
            sample_id="p10k-n0",
            group_id="g-p10k-n0",
            split="train_pilot",
            schema_family="verify_base",
            schema_id="verify_base-en",
            state_lang="en",
            question_lang="en",
            option_lang="en",
            state={"status": "approved by finance and legal"},
            question=NoulQuestion(instructions="Was the request approved by both teams?"),
            gold_id="true",
            gold_source="test",
        ),
    ]


def test_build_v2_gold_plus_dataset_converters_pairs_and_leakage_audit() -> None:
    from piedecision.dataset_v2 import build_v2_gold_plus_dataset

    sources = _make_synthetic_public_sources()
    base_samples = _make_base_pure10k_subset()

    # Include a colliding BoolQ passage in excluded_samples to confirm leakage filtering works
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

    rows, manifest = build_v2_gold_plus_dataset(
        base_samples=base_samples,
        sources=sources,  # type: ignore[arg-type]
        excluded_samples=excluded,
        seed=42,
        n_boolq=20,
        n_anli_noul=20,
        n_anli_choice=15,
        n_multirc=20,
        n_race=20,
        n_helpsteer2=25,
        n_prog_noul=24,
        n_prog_score=20,
        n_prog_joint_choice=20,
        n_pair_score_cum=16,
        n_pair_choice_ind=16,
        n_pair_joint_marg=16,
        n_pair_negation=20,
        n_pair_monotonic=20,
        n_pair_irrelevant=12,
        n_pair_pairwise_iia=12,
    )

    assert len(rows) > len(base_samples)
    by_id = {s.sample_id: s for s in rows}
    assert len(by_id) == len(rows), "Duplicate sample_id emitted!"

    # Zero group_id or text-fingerprint overlap with excluded dev sample
    assert "dev-leak-g1" not in {s.group_id for s in rows}
    assert manifest["leakage_check"]["passed"] is True
    assert manifest["leakage_check"]["group_overlap"] == 0
    assert manifest["leakage_check"]["fingerprint_overlap"] == 0

    # Verify all 5 public gold sources present with exact gold_id
    gold_sources = {s.gold_source for s in rows}
    for req_src in (
        "boolq_gold",
        "anli_gold",
        "multirc_gold",
        "race_gold",
        "helpsteer2_gold",
    ):
        assert req_src in gold_sources, f"Missing public gold source {req_src}"

    # Verify custom noul_descriptions present on both ANLI & programmatic Noul
    custom_noul_rows = [
        s
        for s in rows
        if s.question.type == "noul"
        and isinstance((s.metadata or {}).get("noul_descriptions"), dict)
    ]
    assert len(custom_noul_rows) >= 10

    # Verify all b2_pair references exist, satisfy build_coupled_pair_specs, and K <= 8
    pair_counts: dict[str, int] = {}
    for s in rows:
        if s.question.type == "choice":
            assert 2 <= len(s.question.options) <= 8
        assert s.gold_id is not None or s.gold_source == "v13_thinking_marginal_kd"
        b2m = (s.metadata or {}).get("b2_pair")
        if not isinstance(b2m, dict):
            continue
        base_id = str(b2m["base_sample_id"])
        assert base_id in by_id, f"Missing base_sample_id={base_id} for {s.sample_id}"
        base_s = by_id[base_id]
        pair_kind = str(b2m["pair_kind"])
        rel_fam = str(b2m.get("relation_family", pair_kind))
        pair_counts[rel_fam] = pair_counts.get(rel_fam, 0) + 1

        specs = build_coupled_pair_specs([base_s, s], {base_id: 0, s.sample_id: 1})
        assert len(specs) == 1
        assert specs[0].pair_kind == pair_kind

        if pair_kind == "irrelevant_option":
            assert len(s.question.canonical_option_ids()) == len(base_s.question.canonical_option_ids()) + 1
            keep = list(b2m["keep_indices"])
            assert len(keep) == len(base_s.question.canonical_option_ids())
            assert s.gold_id == base_s.gold_id
        elif pair_kind == "monotonic_geq":
            # Guaranteed logical consistency: weak >= strong (never weak=false & strong=true)
            assert not (base_s.gold_id == "false" and s.gold_id == "true")
        elif rel_fam in ("negation_wrapper", "compound_negation"):
            assert s.gold_id != base_s.gold_id

    for req_rel in (
        "score_cumulative",
        "choice_indicator",
        "pair_choice_marginals",
        "negation_wrapper",
        "threshold_sweep",
        "boolean_logic",
        "irrelevant_option",
        "pairwise_iia",
    ):
        assert pair_counts.get(req_rel, 0) > 0, f"Missing coupled pair relation {req_rel}"

    # Verify bilingual EN/VI programmatic long-context coverage
    prog_rows = [s for s in rows if s.schema_family.startswith("v2_prog_")]
    assert {"en", "vi"}.issubset({s.state_lang for s in prog_rows})
    assert manifest["total_rows"] == len(rows)
