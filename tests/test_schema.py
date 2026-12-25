"""Tests for PieDecision v0 API contract, dataset sample, and teacher label schemas."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from piedecision.schema import (
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionRequest,
    DecisionResponse,
    DecisionSample,
    ErrorCode,
    NoulAnswer,
    NoulQuestion,
    PieDecisionError,
    ScoreAnswer,
    ScoreQuestion,
    TeacherLabelRow,
    format_level_key,
    validate_response_against_request,
)


def _example_request_dict() -> dict:
    return {
        "state": {"message": "Tôi bị trừ tiền hai lần cho đơn 502. Nhờ kiểm tra giúp."},
        "questions": {
            "route": {
                "type": "choice",
                "instructions": "Đội nào nên nhận yêu cầu này?",
                "options": [
                    {"id": "pay", "description": "Thanh toán, giao dịch trùng, hóa đơn"},
                    {"id": "ship", "description": "Giao nhận, thất lạc kiện hàng"},
                    {"id": "other", "description": "Ngoài hai nhóm trên"},
                ],
            },
            "resolved": {
                "type": "noul",
                "instructions": "Tin nhắn có xác nhận rằng tiền đã được hoàn không?",
            },
            "impact": {
                "type": "score",
                "instructions": "Mức ảnh hưởng cao nhất đã được nêu là gì?",
                "levels": [
                    {"value": 0, "description": "Chỉ hỏi thông tin"},
                    {"value": 1, "description": "Bất tiện nhỏ, chưa mất tiền"},
                    {"value": 2, "description": "Một giao dịch có sai lệch tiền"},
                    {"value": 3, "description": "Nhiều đơn riêng biệt bị ảnh hưởng"},
                    {"value": 4, "description": "Sự cố trên diện rộng"},
                ],
            },
        },
    }


def _example_response_dict() -> dict:
    return {
        "answers": {
            "route": {
                "type": "choice",
                "choice": "pay",
                "probabilities": {"pay": 0.90, "ship": 0.03, "other": 0.07},
                "p_max": 0.90,
            },
            "resolved": {"type": "noul", "p_true": 0.04},
            "impact": {
                "type": "score",
                "probabilities": {"0": 0.01, "1": 0.04, "2": 0.85, "3": 0.08, "4": 0.02},
                "expected": 2.06,
            },
        }
    }


def test_accepts_plan_section_2_example_request_and_response() -> None:
    req = DecisionRequest.model_validate(_example_request_dict())
    resp = DecisionResponse.model_validate(_example_response_dict())

    assert isinstance(req.questions["route"], ChoiceQuestion)
    assert isinstance(req.questions["resolved"], NoulQuestion)
    assert isinstance(req.questions["impact"], ScoreQuestion)
    assert isinstance(resp.answers["route"], ChoiceAnswer)
    assert isinstance(resp.answers["resolved"], NoulAnswer)
    assert isinstance(resp.answers["impact"], ScoreAnswer)

    validate_response_against_request(req, resp)


def test_rejects_choice_with_duplicate_option_ids() -> None:
    with pytest.raises(ValidationError):
        ChoiceQuestion(
            type="choice",
            instructions="Pick one",
            options=[
                {"id": "pay", "description": "Payments"},
                {"id": "pay", "description": "Duplicate ID"},
            ],
        )


@pytest.mark.parametrize("num_options", [1, 9])
def test_rejects_choice_outside_k_2_to_8(num_options: int) -> None:
    with pytest.raises(ValidationError):
        ChoiceQuestion(
            type="choice",
            instructions="Pick one",
            options=[
                {"id": f"opt_{i}", "description": f"Option {i}"}
                for i in range(num_options)
            ],
        )


def test_rejects_empty_descriptions_and_instructions() -> None:
    with pytest.raises(ValidationError):
        ChoiceQuestion(
            type="choice",
            instructions="   ",
            options=[
                {"id": "a", "description": "Valid"},
                {"id": "b", "description": "Valid 2"},
            ],
        )
    with pytest.raises(ValidationError):
        ChoiceQuestion(
            type="choice",
            instructions="Valid question",
            options=[
                {"id": "a", "description": "   "},
                {"id": "b", "description": "Valid 2"},
            ],
        )
    with pytest.raises(ValidationError):
        NoulQuestion(type="noul", instructions="")


def test_rejects_non_increasing_score_levels() -> None:
    with pytest.raises(ValidationError):
        ScoreQuestion(
            type="score",
            instructions="Rate severity",
            levels=[
                {"value": 0, "description": "Low"},
                {"value": 2, "description": "High"},
                {"value": 1, "description": "Out of order"},
            ],
        )
    with pytest.raises(ValidationError):
        ScoreQuestion(
            type="score",
            instructions="Rate severity",
            levels=[
                {"value": 1, "description": "Low"},
                {"value": 1, "description": "Duplicate level"},
            ],
        )


def test_rejects_boolean_or_non_finite_score_values() -> None:
    with pytest.raises(ValidationError):
        ScoreQuestion(
            type="score",
            instructions="Rate",
            levels=[
                {"value": False, "description": "Bool should fail"},
                {"value": True, "description": "Bool should fail"},
            ],
        )
    with pytest.raises(ValidationError):
        ScoreQuestion(
            type="score",
            instructions="Rate",
            levels=[
                {"value": 0, "description": "Low"},
                {"value": math.inf, "description": "Infinite"},
            ],
        )


def test_rejects_request_with_zero_or_more_than_8_questions() -> None:
    with pytest.raises(ValidationError):
        DecisionRequest(state={"text": "hello"}, questions={})

    too_many = {
        f"q{i}": {"type": "noul", "instructions": f"Is statement {i} true?"}
        for i in range(9)
    }
    with pytest.raises(ValidationError):
        DecisionRequest(state={"text": "hello"}, questions=too_many)


def test_rejects_empty_or_non_finite_state() -> None:
    q = {"q1": {"type": "noul", "instructions": "Valid?"}}
    with pytest.raises(ValidationError):
        DecisionRequest(state="   ", questions=q)
    with pytest.raises(ValidationError):
        DecisionRequest(state={}, questions=q)
    with pytest.raises(ValidationError):
        DecisionRequest(state={"amount": float("nan")}, questions=q)


def test_rejects_invalid_probability_sums_and_non_finite_values() -> None:
    with pytest.raises(ValidationError):
        ChoiceAnswer(
            type="choice",
            choice="a",
            probabilities={"a": 0.6, "b": 0.3},
            p_max=0.6,
        )
    with pytest.raises(ValidationError):
        ChoiceAnswer(
            type="choice",
            choice="b",
            probabilities={"a": 0.9, "b": 0.1},
            p_max=0.9,
        )
    with pytest.raises(ValidationError):
        NoulAnswer(type="noul", p_true=1.01)
    with pytest.raises(ValidationError):
        NoulAnswer(type="noul", p_true=float("nan"))
    with pytest.raises(ValidationError):
        ScoreAnswer(
            type="score",
            probabilities={"0": 0.5, "1": 0.5002},
            expected=0.5,
        )


def test_validate_response_against_request_catches_mismatches() -> None:
    req = DecisionRequest.model_validate(_example_request_dict())
    bad_resp_data = _example_response_dict()
    bad_resp_data["answers"]["route"]["probabilities"] = {"wrong": 0.9, "ship": 0.03, "other": 0.07}
    bad_resp_data["answers"]["route"]["choice"] = "wrong"
    bad_resp = DecisionResponse.model_validate(bad_resp_data)

    with pytest.raises(PieDecisionError) as exc_info:
        validate_response_against_request(req, bad_resp)
    assert exc_info.value.code == ErrorCode.INVALID_SCHEMA

    bad_expected_data = _example_response_dict()
    bad_expected_data["answers"]["impact"]["expected"] = 3.50
    bad_expected = DecisionResponse.model_validate(bad_expected_data)
    with pytest.raises(PieDecisionError) as exc_info2:
        validate_response_against_request(req, bad_expected)
    assert exc_info2.value.code == ErrorCode.INVALID_SCHEMA


def test_format_level_key_handles_ints_and_floats() -> None:
    assert format_level_key(0) == "0"
    assert format_level_key(2.0) == "2"
    assert format_level_key(2.5) == "2.5"


def test_decision_sample_validates_gold_id_against_question() -> None:
    sample = DecisionSample(
        sample_id="vi-0502-route",
        group_id="case-0502",
        split="fixtures",
        schema_family="support_routing",
        schema_id="support-route-v1",
        state_lang="vi",
        question_lang="vi",
        option_lang="vi",
        state={"message": "Tôi bị trừ tiền hai lần."},
        question=ChoiceQuestion(
            type="choice",
            instructions="Đội nào xử lý?",
            options=[
                {"id": "pay", "description": "Thanh toán"},
                {"id": "ship", "description": "Giao nhận"},
            ],
        ),
        gold_id="pay",
        gold_source="human",
    )
    assert sample.gold_id == "pay"
    assert sample.canonical_option_ids() == ["pay", "ship"]

    with pytest.raises(ValidationError):
        DecisionSample(
            sample_id="vi-bad",
            group_id="case-bad",
            split="fixtures",
            schema_family="support_routing",
            schema_id="support-route-v1",
            state_lang="vi",
            question_lang="vi",
            option_lang="vi",
            state={"message": "Test"},
            question=NoulQuestion(type="noul", instructions="Is it refunded?"),
            gold_id="yes",  # must be "true" or "false"
            gold_source="rule",
        )


def test_teacher_label_row_validates_lengths_and_logprobs() -> None:
    row = TeacherLabelRow(
        sample_id="vi-0502-route",
        group_id="case-0502",
        split="train_pilot",
        schema_id="support-route-v1",
        kind="choice",
        option_ids=["pay", "ship", "other"],
        codes_by_option=["B", "A", "C"],
        logp_vocab=[-0.32850407, -3.72970145, -2.88240359],
        valid_mass=0.8,
        gold_id="pay",
        gold_source="human",
        teacher_run_id="t38-pilot-01",
        permutation=0,
        prompt_hash="abc123",
    )
    assert len(row.logp_vocab) == 3

    with pytest.raises(ValidationError):
        TeacherLabelRow(
            sample_id="vi-0502-route",
            group_id="case-0502",
            split="train_pilot",
            schema_id="support-route-v1",
            kind="choice",
            option_ids=["pay", "ship"],
            codes_by_option=["A", "B"],
            logp_vocab=[0.5, -1.0],  # positive log-prob is impossible
            valid_mass=0.8,
            gold_id="pay",
            gold_source="human",
            teacher_run_id="t38-pilot-01",
            permutation=0,
            prompt_hash="abc123",
        )
