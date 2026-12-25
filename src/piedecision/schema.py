"""Core v0 API contract, dataset sample, and teacher label schemas."""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PROB_SUM_TOLERANCE = 1e-5
MAX_QUESTIONS_PER_REQUEST = 8
MIN_OPTIONS = 2
MAX_OPTIONS = 8

SplitName = Literal[
    "fixtures",
    "train_pilot",
    "dev",
    "cal_fit",
    "policy",
    "test_locked",
    "ood",
]
QuestionKind = Literal["choice", "noul", "score"]


class ErrorCode(StrEnum):
    """Structured error codes for validation, prompt budgeting, and inference."""

    INVALID_SCHEMA = "INVALID_SCHEMA"
    PROMPT_TOO_LONG = "PROMPT_TOO_LONG"
    TOKENIZATION_CODE_CONFLICT = "TOKENIZATION_CODE_CONFLICT"
    LOW_VALID_MASS = "LOW_VALID_MASS"
    INFERENCE_ERROR = "INFERENCE_ERROR"


class PieDecisionError(Exception):
    """Domain error carrying a machine-readable ErrorCode and structured details."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(f"[{code.value}] {message}")
        self.code = code
        self.message = message
        self.details = details or {}


def _require_non_empty_str(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value.strip()


def _validate_finite_json(value: Any, path: str = "state") -> None:
    """Recursively verify that JSON-like values contain no NaN/Inf floats."""
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} contains non-finite float: {value!r}")
        return
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError(f"{path} dict keys must be strings, got {type(k).__name__}")
            _validate_finite_json(v, f"{path}.{k}")
        return
    if isinstance(value, list):
        for idx, item in enumerate(value):
            _validate_finite_json(item, f"{path}[{idx}]")
        return
    if value is None or isinstance(value, (str, int, bool)):
        return
    raise ValueError(f"{path} contains unsupported type: {type(value).__name__}")


def format_level_key(value: int | float) -> str:
    """Format a score level numeric value consistently as a canonical string key."""
    if isinstance(value, bool):
        raise ValueError("Score level value must not be a boolean")
    if isinstance(value, int):
        return str(value)
    if not math.isfinite(value):
        raise ValueError("Score level value must be finite")
    if value.is_integer():
        return str(int(value))
    return format(value, "g")


class ChoiceOption(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    description: str

    @field_validator("id")
    @classmethod
    def _check_id(cls, v: str) -> str:
        return _require_non_empty_str(v, "option.id")

    @field_validator("description")
    @classmethod
    def _check_description(cls, v: str) -> str:
        return _require_non_empty_str(v, "option.description")


class ChoiceQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["choice"] = "choice"
    instructions: str
    options: list[ChoiceOption]

    @field_validator("instructions")
    @classmethod
    def _check_instructions(cls, v: str) -> str:
        return _require_non_empty_str(v, "instructions")

    @model_validator(mode="after")
    def _check_options(self) -> ChoiceQuestion:
        if not (MIN_OPTIONS <= len(self.options) <= MAX_OPTIONS):
            raise ValueError(
                f"choice question requires between {MIN_OPTIONS} and {MAX_OPTIONS} options, "
                f"got {len(self.options)}"
            )
        seen: set[str] = set()
        for opt in self.options:
            if opt.id in seen:
                raise ValueError(f"duplicate option id: {opt.id!r}")
            seen.add(opt.id)
        return self

    def canonical_option_ids(self) -> list[str]:
        return [opt.id for opt in self.options]


class NoulQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["noul"] = "noul"
    instructions: str

    @field_validator("instructions")
    @classmethod
    def _check_instructions(cls, v: str) -> str:
        return _require_non_empty_str(v, "instructions")

    def canonical_option_ids(self) -> list[str]:
        return ["true", "false"]


class ScoreLevel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: int | float
    description: str

    @field_validator("value", mode="before")
    @classmethod
    def _reject_bool(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("score level value must be a number, not bool")
        return v

    @field_validator("value")
    @classmethod
    def _check_finite(cls, v: int | float) -> int | float:
        if not math.isfinite(float(v)):
            raise ValueError("score level value must be finite")
        return v

    @field_validator("description")
    @classmethod
    def _check_description(cls, v: str) -> str:
        return _require_non_empty_str(v, "level.description")


class ScoreQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["score"] = "score"
    instructions: str
    levels: list[ScoreLevel]

    @field_validator("instructions")
    @classmethod
    def _check_instructions(cls, v: str) -> str:
        return _require_non_empty_str(v, "instructions")

    @model_validator(mode="after")
    def _check_levels(self) -> ScoreQuestion:
        if not (MIN_OPTIONS <= len(self.levels) <= MAX_OPTIONS):
            raise ValueError(
                f"score question requires between {MIN_OPTIONS} and {MAX_OPTIONS} levels, "
                f"got {len(self.levels)}"
            )
        prev = None
        seen_keys: set[str] = set()
        for lvl in self.levels:
            val = float(lvl.value)
            if prev is not None and not (val > prev):
                raise ValueError(
                    f"score levels must have strictly increasing values ({val} <= {prev})"
                )
            prev = val
            key = format_level_key(lvl.value)
            if key in seen_keys:
                raise ValueError(f"duplicate formatted level key: {key!r}")
            seen_keys.add(key)
        return self

    def canonical_option_ids(self) -> list[str]:
        return [format_level_key(lvl.value) for lvl in self.levels]


Question = Annotated[
    ChoiceQuestion | NoulQuestion | ScoreQuestion,
    Field(discriminator="type"),
]

StatePayload = dict[str, Any] | list[Any] | str


class DecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    state: StatePayload
    questions: dict[str, Question]

    @field_validator("state")
    @classmethod
    def _check_state(cls, v: StatePayload) -> StatePayload:
        if isinstance(v, str):
            if not v.strip():
                raise ValueError("state string must not be empty or whitespace")
        elif isinstance(v, (dict, list)):
            if len(v) == 0:
                raise ValueError("state container must not be empty")
        else:
            raise ValueError("state must be a non-empty string, dict, or list")
        _validate_finite_json(v, "state")
        return v

    @field_validator("questions")
    @classmethod
    def _check_questions(cls, v: dict[str, Question]) -> dict[str, Question]:
        if not (1 <= len(v) <= MAX_QUESTIONS_PER_REQUEST):
            raise ValueError(
                f"questions must contain between 1 and {MAX_QUESTIONS_PER_REQUEST} items, "
                f"got {len(v)}"
            )
        for key in v:
            _require_non_empty_str(key, "question key")
        return v


def _validate_prob_distribution(probs: dict[str, float], kind: str) -> None:
    if not (MIN_OPTIONS <= len(probs) <= MAX_OPTIONS):
        raise ValueError(
            f"{kind} probabilities must contain {MIN_OPTIONS}..{MAX_OPTIONS} entries, "
            f"got {len(probs)}"
        )
    total = 0.0
    for key, val in probs.items():
        if not key or not key.strip():
            raise ValueError(f"{kind} probability key must be non-empty")
        if not math.isfinite(val) or val < -PROB_SUM_TOLERANCE or val > 1.0 + PROB_SUM_TOLERANCE:
            raise ValueError(f"{kind} probability for {key!r} out of [0, 1]: {val}")
        total += val
    if abs(total - 1.0) > PROB_SUM_TOLERANCE:
        raise ValueError(
            f"{kind} probabilities must sum to 1 within {PROB_SUM_TOLERANCE}, got {total}"
        )


class ChoiceAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["choice"] = "choice"
    choice: str
    probabilities: dict[str, float]
    p_max: float

    @model_validator(mode="after")
    def _check_consistency(self) -> ChoiceAnswer:
        _validate_prob_distribution(self.probabilities, "choice")
        if self.choice not in self.probabilities:
            raise ValueError(f"choice {self.choice!r} not found in probabilities")
        if not math.isfinite(self.p_max):
            raise ValueError("p_max must be finite")
        actual_max = max(self.probabilities.values())
        if abs(self.p_max - actual_max) > PROB_SUM_TOLERANCE:
            raise ValueError(f"p_max ({self.p_max}) must equal max probability ({actual_max})")
        if self.probabilities[self.choice] < actual_max - PROB_SUM_TOLERANCE:
            raise ValueError(
                f"choice {self.choice!r} prob ({self.probabilities[self.choice]}) "
                f"is lower than p_max ({actual_max})"
            )
        return self


class NoulAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["noul"] = "noul"
    p_true: float

    @field_validator("p_true")
    @classmethod
    def _check_p_true(cls, v: float) -> float:
        if not math.isfinite(v) or v < 0.0 or v > 1.0:
            raise ValueError(f"p_true must be finite and within [0, 1], got {v}")
        return v


class ScoreAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["score"] = "score"
    probabilities: dict[str, float]
    expected: float

    @model_validator(mode="after")
    def _check_consistency(self) -> ScoreAnswer:
        _validate_prob_distribution(self.probabilities, "score")
        if not math.isfinite(self.expected):
            raise ValueError("expected score must be finite")
        return self


Answer = Annotated[
    ChoiceAnswer | NoulAnswer | ScoreAnswer,
    Field(discriminator="type"),
]


class DecisionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answers: dict[str, Answer]


def validate_response_against_request(
    request: DecisionRequest,
    response: DecisionResponse,
    expected_tolerance: float = 1e-3,
) -> None:
    """Verify a DecisionResponse strictly satisfies the schema of its DecisionRequest."""
    req_keys = set(request.questions.keys())
    resp_keys = set(response.answers.keys())
    if req_keys != resp_keys:
        raise PieDecisionError(
            ErrorCode.INVALID_SCHEMA,
            "Response question keys do not match request keys",
            {"missing": sorted(req_keys - resp_keys), "extra": sorted(resp_keys - req_keys)},
        )

    for q_key, question in request.questions.items():
        answer = response.answers[q_key]
        if question.type != answer.type:
            raise PieDecisionError(
                ErrorCode.INVALID_SCHEMA,
                f"Question {q_key!r} expected answer type {question.type!r}, got {answer.type!r}",
            )
        if isinstance(question, ChoiceQuestion) and isinstance(answer, ChoiceAnswer):
            expected_ids = set(question.canonical_option_ids())
            actual_ids = set(answer.probabilities.keys())
            if expected_ids != actual_ids:
                raise PieDecisionError(
                    ErrorCode.INVALID_SCHEMA,
                    f"Choice probabilities for {q_key!r} do not match declared option IDs",
                    {"expected": sorted(expected_ids), "actual": sorted(actual_ids)},
                )
        elif isinstance(question, ScoreQuestion) and isinstance(answer, ScoreAnswer):
            expected_keys = question.canonical_option_ids()
            if set(expected_keys) != set(answer.probabilities.keys()):
                raise PieDecisionError(
                    ErrorCode.INVALID_SCHEMA,
                    f"Score probabilities for {q_key!r} do not match declared levels",
                    {"expected": expected_keys, "actual": sorted(answer.probabilities.keys())},
                )
            computed_expected = sum(
                float(lvl.value) * answer.probabilities[format_level_key(lvl.value)]
                for lvl in question.levels
            )
            if abs(computed_expected - answer.expected) > expected_tolerance:
                raise PieDecisionError(
                    ErrorCode.INVALID_SCHEMA,
                    f"Score expected value mismatch for {q_key!r}: "
                    f"got {answer.expected}, computed {computed_expected:.6f}",
                )


class DecisionSample(BaseModel):
    """Canonical single-(state, question) dataset unit used across splits and pipelines."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str
    group_id: str
    split: SplitName
    schema_family: str
    schema_id: str
    state_lang: str
    question_lang: str
    option_lang: str
    state: StatePayload
    question: Question
    gold_id: str | None = None
    gold_source: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator(
        "sample_id",
        "group_id",
        "schema_family",
        "schema_id",
        "state_lang",
        "question_lang",
        "option_lang",
    )
    @classmethod
    def _check_non_empty_meta(cls, v: str, info: Any) -> str:
        return _require_non_empty_str(v, str(info.field_name))

    @field_validator("state")
    @classmethod
    def _check_state(cls, v: StatePayload) -> StatePayload:
        if isinstance(v, str) and not v.strip():
            raise ValueError("state string must not be empty")
        if isinstance(v, (dict, list)) and len(v) == 0:
            raise ValueError("state container must not be empty")
        _validate_finite_json(v, "state")
        return v

    def canonical_option_ids(self) -> list[str]:
        return self.question.canonical_option_ids()

    @model_validator(mode="after")
    def _check_gold(self) -> DecisionSample:
        if self.gold_id is not None:
            valid_ids = self.canonical_option_ids()
            if self.gold_id not in valid_ids:
                raise ValueError(
                    f"gold_id {self.gold_id!r} not in canonical option IDs {valid_ids}"
                )
        return self


class TeacherLabelRow(BaseModel):
    """Parquet row schema for one teacher scoring pass in canonical option order."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str
    group_id: str
    split: SplitName
    schema_id: str
    kind: QuestionKind
    option_ids: list[str]
    codes_by_option: list[str]
    logp_vocab: list[float]
    valid_mass: float
    gold_id: str | None = None
    gold_source: str | None = None
    teacher_run_id: str
    permutation: int = Field(ge=0)
    prompt_hash: str

    @model_validator(mode="after")
    def _check_vectors(self) -> TeacherLabelRow:
        k = len(self.option_ids)
        if not (MIN_OPTIONS <= k <= MAX_OPTIONS):
            raise ValueError(f"option_ids length must be in {MIN_OPTIONS}..{MAX_OPTIONS}, got {k}")
        if len(set(self.option_ids)) != k:
            raise ValueError("option_ids must be unique")
        if len(self.codes_by_option) != k or len(set(self.codes_by_option)) != k:
            raise ValueError("codes_by_option must have K unique codes")
        if len(self.logp_vocab) != k:
            raise ValueError("logp_vocab must match option_ids length")
        for lp in self.logp_vocab:
            if not math.isfinite(lp) or lp > 1e-6:
                raise ValueError(f"logp_vocab values must be finite and <= 0, got {lp}")
        if (
            not math.isfinite(self.valid_mass)
            or self.valid_mass < 0.0
            or self.valid_mass > 1.0 + PROB_SUM_TOLERANCE
        ):
            raise ValueError(f"valid_mass out of [0, 1]: {self.valid_mass}")
        if self.gold_id is not None and self.gold_id not in self.option_ids:
            raise ValueError(f"gold_id {self.gold_id!r} not in option_ids")
        return self
