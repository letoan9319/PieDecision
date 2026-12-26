"""TDD tests for typesafeAI/evalsafe-customer-service adapter and reference comparison."""

from __future__ import annotations

import json
import math

import numpy as np

from piedecision.evalsafe_eval import (
    compute_evalsafe_metrics,
    evalsafe_row_to_rendered_prompt,
    extract_reference_probs,
)
from piedecision.serve import ScoringResult


def test_evalsafe_row_to_rendered_prompt_handles_custom_noul_choice_and_score() -> None:
    state_json = json.dumps({"conversation": [{"speaker": "customer", "text": "Refund my card!"}]})

    noul_row = {
        "question_instance_id": "q-noul-1",
        "kind": "noul",
        "state_json": state_json,
        "question_json": json.dumps(
            {
                "type": "noul",
                "instructions": "Does the customer ask for money back?",
                "criteria": {
                    "true": "Customer explicitly asks for a refund or credit.",
                    "false": "Customer does not ask for money back.",
                },
            }
        ),
    }
    rp_noul = evalsafe_row_to_rendered_prompt(noul_row)
    assert rp_noul.canonical_option_ids == ["true", "false"]
    assert "Customer explicitly asks for a refund or credit." in rp_noul.user_prompt

    choice_row = {
        "question_instance_id": "q-choice-1",
        "kind": "choice",
        "state_json": state_json,
        "question_json": json.dumps(
            {
                "type": "choice",
                "instructions": "Desired outcome?",
                "criteria": {
                    "money_back": "Refund or fee waiver",
                    "fix": "Repair or replace",
                },
            }
        ),
    }
    rp_choice = evalsafe_row_to_rendered_prompt(choice_row)
    assert rp_choice.canonical_option_ids == ["money_back", "fix"]

    score_row = {
        "question_instance_id": "q-score-1",
        "kind": "score",
        "state_json": state_json,
        "question_json": json.dumps(
            {
                "type": "score",
                "instructions": "How frustrated is the customer?",
                "criteria": ["Calm", "Mildly annoyed", "Angry"],
            }
        ),
    }
    rp_score = evalsafe_row_to_rendered_prompt(score_row)
    assert rp_score.canonical_option_ids == ["0", "1", "2"]
    assert "0: Calm" in rp_score.user_prompt


def test_extract_reference_probs_and_compute_evalsafe_metrics() -> None:
    rows = [
        {
            "question_instance_id": "id1",
            "kind": "noul",
            "canonical_option_ids": ["true", "false"],
            "consensus": {
                "status": "answered",
                "answer_json": "true",
                "probabilities": [
                    {"option": "false", "probability": 0.1},
                    {"option": "true", "probability": 0.9},
                ],
            },
            "openai": {
                "status": "answered",
                "answer_json": "true",
                "probabilities": [
                    {"option": "true", "probability": 0.95},
                    {"option": "false", "probability": 0.05},
                ],
            },
            "anthropic": {
                "status": "not_answered",
                "answer_json": None,
                "probabilities": None,
            },
        },
        {
            "question_instance_id": "id2",
            "kind": "choice",
            "canonical_option_ids": ["a", "b"],
            "consensus": {
                "status": "answered",
                "answer_json": '"b"',
                "probabilities": [
                    {"option": "a", "probability": 0.2},
                    {"option": "b", "probability": 0.8},
                ],
            },
            "openai": {
                "status": "answered",
                "answer_json": '"b"',
                "probabilities": [
                    {"option": "a", "probability": 0.2},
                    {"option": "b", "probability": 0.8},
                ],
            },
            "anthropic": {
                "status": "answered",
                "answer_json": '"b"',
                "probabilities": [
                    {"option": "a", "probability": 0.2},
                    {"option": "b", "probability": 0.8},
                ],
            },
        },
    ]

    p_ref = extract_reference_probs(rows[0]["consensus"], ["true", "false"])
    assert p_ref is not None
    assert np.allclose(p_ref, [0.9, 0.1])
    assert extract_reference_probs(rows[0]["anthropic"], ["true", "false"]) is None

    scores = {
        "id1": ScoringResult(logp_vocab=np.log(np.array([0.9, 0.1], dtype=np.float32)), valid_mass=0.99),
        "id2": ScoringResult(logp_vocab=np.log(np.array([0.2, 0.8], dtype=np.float32)), valid_mass=0.99),
    }
    metrics = compute_evalsafe_metrics(rows, scores, temperature_by_type={"noul": 1.0, "choice": 1.0})
    cons = metrics["by_reference"]["consensus"]
    assert cons["n"] == 2
    assert math.isclose(cons["agreement"], 1.0, abs_tol=1e-9)
    assert cons["tv_vs_ref"] < 1e-6
    assert cons["brier_vs_ref_probs"] < 1e-6
    assert metrics["by_reference"]["anthropic"]["n"] == 1
