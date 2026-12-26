"""Unit tests for JevBench wire-format adapter, cached/cascade evaluators, and gold scoring."""

from __future__ import annotations

import math

import numpy as np
import pytest

from piedecision.jevbench_eval import (
    compute_jevbench_gold_metrics,
    jevbench_question_to_piedecision,
    make_cached_jevbench_callable,
    make_cascade_jevbench_callable,
    make_jevbench_callable,
    render_jevbench_prompt,
    scoring_result_to_jevbench_answer,
)
from piedecision.prompts import RenderedPrompt
from piedecision.schema import ChoiceQuestion, NoulQuestion, ScoreQuestion
from piedecision.serve import (
    CascadedDecisionService,
    CascadePolicy,
    DecisionService,
    ScoringResult,
)


class _DeterministicDummyBackend:
    """Simple test backend scoring options deterministically by prompt_hash."""

    def __init__(self, *, bias_first: float = 1.5, valid_mass: float = 0.99) -> None:
        self.bias_first = bias_first
        self.valid_mass = valid_mass

    def score_batch(self, prompts: list[RenderedPrompt]) -> list[ScoringResult]:
        out: list[ScoringResult] = []
        for rp in prompts:
            k = len(rp.canonical_option_ids)
            logits = np.zeros(k, dtype=np.float64)
            logits[0] = self.bias_first
            lse = float(np.logaddexp.reduce(logits))
            logp = (logits - lse + math.log(self.valid_mass)).astype(np.float32)
            out.append(ScoringResult(logp_vocab=logp, valid_mass=self.valid_mass))
        return out


def test_jevbench_question_conversion_preserves_order_and_handles_empty_descriptions() -> None:
    q_noul = jevbench_question_to_piedecision({"type": "noul", "instructions": "Is it broken?"})
    assert isinstance(q_noul, NoulQuestion)
    assert q_noul.instructions == "Is it broken?"

    q_choice = jevbench_question_to_piedecision(
        {
            "type": "choice",
            "instructions": "Pick team",
            "criteria": {"zeta": "Second team", "alpha": "   ", "mid": "Middle"},
        }
    )
    assert isinstance(q_choice, ChoiceQuestion)
    assert q_choice.canonical_option_ids() == ["zeta", "alpha", "mid"]
    assert q_choice.options[1].description == "alpha"

    q_score = jevbench_question_to_piedecision(
        {
            "type": "score",
            "instructions": "Rate risk",
            "criteria": ["Low", "", "High"],
        }
    )
    assert isinstance(q_score, ScoreQuestion)
    assert q_score.canonical_option_ids() == ["0", "1", "2"]
    assert q_score.levels[1].description == "1"


def test_render_jevbench_prompt_distinguishes_option_order_for_honest_rep() -> None:
    state = "Customer ticket: nightly export failed 5 times."
    q_ab = {
        "type": "choice",
        "instructions": "Which team?",
        "criteria": {"eng": "Engineering team", "bill": "Billing team"},
    }
    q_ba = {
        "type": "choice",
        "instructions": "Which team?",
        "criteria": {"bill": "Billing team", "eng": "Engineering team"},
    }
    rp_ab = render_jevbench_prompt(state, q_ab, question_key="q1")
    rp_ba = render_jevbench_prompt(state, q_ba, question_key="q1")
    rp_ab_renamed = render_jevbench_prompt(state, q_ab, question_key="renamed_key")

    assert rp_ab.prompt_hash != rp_ba.prompt_hash
    assert rp_ab.prompt_hash == rp_ab_renamed.prompt_hash
    assert rp_ab.canonical_option_ids == ["eng", "bill"]
    assert rp_ba.canonical_option_ids == ["bill", "eng"]


def test_scoring_result_to_jevbench_answer_temperature_scaling() -> None:
    q_noul = {"type": "noul", "instructions": "Broken?"}
    res = ScoringResult(logp_vocab=np.array([-0.2, -1.7], dtype=np.float32), valid_mass=0.98)
    ans_t1 = scoring_result_to_jevbench_answer(q_noul, res, temperature_cal=1.0)
    ans_t05 = scoring_result_to_jevbench_answer(q_noul, res, temperature_cal=0.5)
    assert ans_t1["type"] == "noul"
    assert ans_t05["noul"] > ans_t1["noul"]

    q_choice = {
        "type": "choice",
        "instructions": "Team?",
        "criteria": {"eng": "Engineering", "ops": "Ops"},
    }
    ans_c = scoring_result_to_jevbench_answer(q_choice, res, temperature_cal=1.0)
    assert ans_c["type"] == "choice"
    assert set(ans_c["probabilities"].keys()) == {"eng", "ops"}
    assert math.isclose(sum(ans_c["probabilities"].values()), 1.0, abs_tol=1e-6)

    q_score = {
        "type": "score",
        "instructions": "Severity?",
        "criteria": ["Low", "High"],
    }
    ans_s = scoring_result_to_jevbench_answer(q_score, res, temperature_cal=1.0)
    assert ans_s["type"] == "score"
    assert set(ans_s["probabilities"].keys()) == {"0", "1"}
    assert math.isclose(sum(ans_s["probabilities"].values()), 1.0, abs_tol=1e-6)


def test_make_jevbench_callable_handles_more_than_eight_questions_and_passes_jb_check() -> None:
    svc = DecisionService(_DeterministicDummyBackend(), temperature_cal=0.8)
    fn = make_jevbench_callable(svc)

    # 12 questions in a single request exceeds DecisionRequest's 8-question limit; must chunk safely
    questions = {f"q_{i}": {"type": "noul", "instructions": f"Check condition {i}?"} for i in range(12)}
    ans = fn("Order #42 delayed.", questions)
    assert len(ans) == 12
    assert all(ans[f"q_{i}"]["type"] == "noul" for i in range(12))

    # Official JevBench wire-format check must pass
    jb = pytest.importorskip("jevbench")
    model = jb.from_callable(fn, name="test-piedecision-dummy")
    jb.check(model)


def test_cached_and_cascade_callables_route_and_fail_loudly_on_missing() -> None:
    state = "Invoice #77 was charged twice."
    q_conf = {"type": "noul", "instructions": "Was customer double-charged?"}
    q_uncert = {
        "type": "choice",
        "instructions": "Which team?",
        "criteria": {"billing": "Billing", "support": "Support"},
    }
    rp_conf = render_jevbench_prompt(state, q_conf)
    rp_uncert = render_jevbench_prompt(state, q_uncert)

    # Tiny is very confident on q_conf (p_true ~ 0.99), uncertain on q_uncert (0.55 vs 0.45)
    tiny_lookup = {
        rp_conf.prompt_hash: ScoringResult(logp_vocab=np.array([-0.01, -4.6], dtype=np.float32), valid_mass=0.99),
        rp_uncert.prompt_hash: ScoringResult(logp_vocab=np.array([-0.6, -0.8], dtype=np.float32), valid_mass=0.99),
    }
    # Standard decisively picks "support" on q_uncert
    std_lookup = {
        rp_conf.prompt_hash: ScoringResult(logp_vocab=np.array([-0.2, -1.6], dtype=np.float32), valid_mass=0.99),
        rp_uncert.prompt_hash: ScoringResult(logp_vocab=np.array([-3.0, -0.05], dtype=np.float32), valid_mass=0.99),
    }

    cached_std = make_cached_jevbench_callable(std_lookup, temperature_cal=1.0)
    with pytest.raises(KeyError):
        cached_std("Unseen state", {"q": q_conf})

    policy = CascadePolicy(
        choice_threshold=0.90,
        noul_t_low=0.12,
        noul_t_high=0.88,
        score_threshold=0.70,
        min_valid_mass=0.80,
    )
    cascade_fn, stats = make_cascade_jevbench_callable(
        tiny_lookup,
        std_lookup,
        policy=policy,
        tiny_temperature_cal=1.0,
        standard_temperature_cal=1.0,
    )
    ans = cascade_fn(state, {"c": q_conf, "u": q_uncert})
    # q_conf stays on Tiny (p_true > 0.98); q_uncert escalates to Standard (support > 0.9)
    assert ans["c"]["noul"] > 0.98
    assert ans["u"]["probabilities"]["support"] > 0.90
    assert stats["total_questions"] == 2
    assert stats["tiny_accepted"] == 1
    assert stats["standard_escalated"] == 1


def test_make_jevbench_callable_supports_cascaded_service_tiers() -> None:
    policy = CascadePolicy(
        choice_threshold=0.95,
        noul_t_low=0.10,
        noul_t_high=0.90,
        score_threshold=0.95,
        min_valid_mass=0.80,
    )
    svc = CascadedDecisionService(
        tiny_backend=_DeterministicDummyBackend(bias_first=0.2),
        standard_backend=_DeterministicDummyBackend(bias_first=3.0),
        policy=policy,
    )
    fn_auto = make_jevbench_callable(svc, tier="auto")
    fn_tiny = make_jevbench_callable(svc, tier="tiny")
    q = {"flag": {"type": "noul", "instructions": "Confirm issue?"}}
    a_auto = fn_auto("State text", q)
    a_tiny = fn_tiny("State text", q)
    assert a_auto["flag"]["noul"] > a_tiny["flag"]["noul"]


def test_compute_jevbench_gold_metrics_matches_exact_leaderboard_formulas() -> None:
    report_dict = {
        "result": {
            "bases": {
                "case_1": {
                    "base": {
                        "q_noul": {"true": 0.8, "false": 0.2},
                        "q_choice": {"a": 0.5, "b": 0.5},  # exact 2-way tie -> 0.5 accuracy credit
                        "q_score": {"0": 0.1, "1": 0.9},
                        "q_unknown": {"true": 0.9, "false": 0.1},
                    }
                }
            }
        }
    }
    gold = {
        "case_1": {
            "q_noul": True,
            "q_choice": "a",
            "q_score": 1,
            "q_unknown": "unknown",
        }
    }
    questions = {
        "case_1": {
            "q_noul": {"type": "noul"},
            "q_choice": {"type": "choice"},
            "q_score": {"type": "score"},
            "q_unknown": {"type": "noul"},
        }
    }
    metrics = compute_jevbench_gold_metrics(report_dict, gold, questions)
    assert metrics["n"] == 3
    assert math.isclose(metrics["accuracy"], (1.0 + 0.5 + 1.0) / 3.0, abs_tol=1e-9)
    expected_brier = (
        ((0.8 - 1.0) ** 2 + (0.2 - 0.0) ** 2)
        + ((0.5 - 1.0) ** 2 + (0.5 - 0.0) ** 2)
        + ((0.1 - 0.0) ** 2 + (0.9 - 1.0) ** 2)
    ) / 3.0
    assert math.isclose(metrics["brier"], expected_brier, abs_tol=1e-9)
    expected_ll = (-math.log(0.8) - math.log(0.5) - math.log(0.9)) / 3.0
    assert math.isclose(metrics["log_loss"], expected_ll, abs_tol=1e-9)
    assert set(metrics["by_type"].keys()) == {"noul", "choice", "score"}
