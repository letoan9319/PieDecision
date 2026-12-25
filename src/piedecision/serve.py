"""v0 DecisionService and optional FastAPI endpoint (POST /v1/decide)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from piedecision.calibrate import apply_temperature
from piedecision.prompts import RenderedPrompt, render_prompt
from piedecision.schema import (
    Answer,
    ChoiceQuestion,
    DecisionRequest,
    DecisionResponse,
    ErrorCode,
    NoulQuestion,
    PieDecisionError,
    ScoreQuestion,
    validate_response_against_request,
)
from piedecision.scoring import (
    build_choice_answer,
    build_noul_answer,
    build_score_answer,
)


@dataclass(frozen=True)
class ScoringResult:
    """Raw vocab log-probabilities in canonical option order and T=1 valid_mass."""

    logp_vocab: np.ndarray
    valid_mass: float


class ScoringBackend(Protocol):
    """Inference backend interface for scoring a batch of rendered A1 prompts."""

    def score_batch(self, prompts: list[RenderedPrompt]) -> list[ScoringResult]: ...


class DecisionService:
    """Stateless v0 decision orchestrator: validate -> render A1 -> score -> calibrate -> verify."""

    def __init__(
        self,
        backend: ScoringBackend,
        *,
        temperature_cal: float = 1.0,
        min_valid_mass: float = 0.80,
        reject_low_valid_mass: bool = False,
        observe_only: bool = True,
    ) -> None:
        if temperature_cal <= 0.0:
            raise ValueError(f"temperature_cal must be > 0, got {temperature_cal}")
        self.backend = backend
        self.temperature_cal = float(temperature_cal)
        self.min_valid_mass = float(min_valid_mass)
        self.reject_low_valid_mass = reject_low_valid_mass
        self.observe_only = observe_only

    def decide(self, request: DecisionRequest) -> tuple[DecisionResponse, dict[str, Any]]:
        """Score all questions in a validated DecisionRequest and return response + telemetry."""
        t0 = time.perf_counter()
        question_keys = list(request.questions.keys())
        rendered_prompts = [
            render_prompt(
                request.state,
                request.questions[q_key],
                permutation=0,
                sample_id=q_key,
            )
            for q_key in question_keys
        ]
        t_render = time.perf_counter()

        results = self.backend.score_batch(rendered_prompts)
        t_score = time.perf_counter()
        if len(results) != len(question_keys):
            raise PieDecisionError(
                ErrorCode.INFERENCE_ERROR,
                f"Backend returned {len(results)} results for {len(question_keys)} questions",
            )

        answers: dict[str, Answer] = {}
        valid_mass_map: dict[str, float] = {}
        low_mass_warnings: list[str] = []

        for q_key, res in zip(question_keys, results, strict=True):
            question = request.questions[q_key]
            valid_mass_map[q_key] = float(res.valid_mass)
            if res.valid_mass < self.min_valid_mass:
                low_mass_warnings.append(q_key)
                if self.reject_low_valid_mass:
                    raise PieDecisionError(
                        ErrorCode.LOW_VALID_MASS,
                        f"Question {q_key!r} valid_mass={res.valid_mass:.4f} < {self.min_valid_mass}",
                        {"question_key": q_key, "valid_mass": float(res.valid_mass)},
                    )

            probs = apply_temperature(res.logp_vocab, self.temperature_cal)
            if isinstance(question, ChoiceQuestion):
                answers[q_key] = build_choice_answer(question.canonical_option_ids(), probs)
            elif isinstance(question, NoulQuestion):
                answers[q_key] = build_noul_answer(probs)
            elif isinstance(question, ScoreQuestion):
                answers[q_key] = build_score_answer(question.levels, probs)

        response = DecisionResponse(answers=answers)
        validate_response_against_request(request, response)
        t_done = time.perf_counter()

        meta = {
            "observe_only": self.observe_only,
            "temperature_cal": self.temperature_cal,
            "valid_mass_by_question": valid_mass_map,
            "low_valid_mass_warnings": low_mass_warnings,
            "latency_ms": {
                "render": (t_render - t0) * 1000.0,
                "score": (t_score - t_render) * 1000.0,
                "postprocess": (t_done - t_score) * 1000.0,
                "total": (t_done - t0) * 1000.0,
            },
        }
        return response, meta


def create_fastapi_app(service: DecisionService) -> Any:
    """Create an optional FastAPI app exposing POST /v1/decide and GET /healthz."""
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse

    api = FastAPI(title="PieDecision System One API", version="0.1.0")

    @api.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {
            "status": "ok",
            "observe_only": service.observe_only,
            "temperature_cal": service.temperature_cal,
        }

    @api.post("/v1/decide", response_model=DecisionResponse)
    def decide_endpoint(request: DecisionRequest) -> Any:
        try:
            response, _meta = service.decide(request)
            return response
        except PieDecisionError as exc:
            status = 422 if exc.code in (ErrorCode.INVALID_SCHEMA, ErrorCode.PROMPT_TOO_LONG) else 500
            return JSONResponse(
                status_code=status,
                content={
                    "error_code": exc.code.value,
                    "message": exc.message,
                    "details": exc.details,
                },
            )

    return api
