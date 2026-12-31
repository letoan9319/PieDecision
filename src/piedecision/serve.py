"""v0 DecisionService and optional FastAPI endpoint (POST /v1/decide)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from piedecision.calibrate import apply_temperature
from piedecision.pointer_prompts import VALID_POINTER_PROMPT_VERSIONS, render_pointer_prompt
from piedecision.prompts import PROMPT_VERSION, RenderedPrompt, render_prompt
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
        choice_multi_perm_threshold: float | None = None,
    ) -> None:
        if temperature_cal <= 0.0:
            raise ValueError(f"temperature_cal must be > 0, got {temperature_cal}")
        self.backend = backend
        self.temperature_cal = float(temperature_cal)
        self.min_valid_mass = float(min_valid_mass)
        self.reject_low_valid_mass = reject_low_valid_mass
        self.observe_only = observe_only
        self.choice_multi_perm_threshold = choice_multi_perm_threshold

    def decide(self, request: DecisionRequest) -> tuple[DecisionResponse, dict[str, Any]]:
        """Score all questions in a validated DecisionRequest and return response + telemetry."""
        t0 = time.perf_counter()
        question_keys = list(request.questions.keys())
        prompt_fmt = str(getattr(self.backend, "prompt_format", PROMPT_VERSION))
        is_pointer = prompt_fmt in VALID_POINTER_PROMPT_VERSIONS
        if is_pointer:
            pointer_prompts = [
                render_pointer_prompt(
                    request.state,
                    request.questions[q_key],
                    permutation=0,
                    sample_id=q_key,
                    prompt_version=prompt_fmt,
                )
                for q_key in question_keys
            ]
            t_render = time.perf_counter()
            results = self.backend.score_pointer_batch(pointer_prompts)  # type: ignore[attr-defined]
        else:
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
        probs_by_key: dict[str, np.ndarray] = {}
        reperm_keys: list[str] = []
        reperm_prompts: list[Any] = []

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
            probs_by_key[q_key] = probs
            if (
                self.choice_multi_perm_threshold is not None
                and isinstance(question, ChoiceQuestion)
                and float(np.max(probs)) < self.choice_multi_perm_threshold
            ):
                reperm_keys.append(q_key)
                if is_pointer:
                    reperm_prompts.append(
                        render_pointer_prompt(
                            request.state,
                            question,
                            permutation=1,
                            sample_id=q_key,
                            prompt_version=prompt_fmt,
                        )
                    )
                else:
                    reperm_prompts.append(
                        render_prompt(
                            request.state,
                            question,
                            permutation=1,
                            sample_id=q_key,
                        )
                    )

        if reperm_prompts:
            reperm_results = (
                self.backend.score_pointer_batch(reperm_prompts)  # type: ignore[attr-defined]
                if is_pointer
                else self.backend.score_batch(reperm_prompts)
            )
            for q_key, res2 in zip(reperm_keys, reperm_results, strict=True):
                probs2 = apply_temperature(res2.logp_vocab, self.temperature_cal)
                avg_p = 0.5 * (probs_by_key[q_key] + probs2)
                probs_by_key[q_key] = avg_p / float(np.sum(avg_p))
                valid_mass_map[q_key] = min(valid_mass_map[q_key], float(res2.valid_mass))

        for q_key in question_keys:
            question = request.questions[q_key]
            probs = probs_by_key[q_key]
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
            "multi_perm_rescored": reperm_keys,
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


def create_fastapi_app(
    service: DecisionService,
    *,
    model_name: str = "piedecision",
    api_key: str | None = None,
    strict_model_name: bool = False,
) -> Any:
    """Create FastAPI app exposing `POST /v1/systemone`, `POST /v1/decide`, `/v1/models`, `/healthz`."""
    from fastapi import Body, FastAPI, Header
    from fastapi.responses import JSONResponse

    from piedecision.systemone import SystemOneError, SystemOneHandler

    systemone_handler = SystemOneHandler(
        service,
        default_model_name=model_name,
        strict_model_name=strict_model_name,
        api_key=api_key,
    )
    api = FastAPI(title="PieDecision System One API", version="1.3.0")

    @api.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {
            "status": "ok",
            "models": [m["id"] for m in systemone_handler.list_models()],
            "observe_only": service.observe_only,
            "temperature_cal": service.temperature_cal,
        }

    @api.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {"models": systemone_handler.list_models()}

    @api.post("/v1/systemone")
    def systemone_endpoint(
        payload: dict[str, Any] = Body(...),  # noqa: B008
        authorization: str | None = Header(default=None),
    ) -> Any:
        try:
            result, timings = systemone_handler.handle_with_timings(
                payload, authorization=authorization
            )
            return JSONResponse(
                status_code=200,
                content=result,
                headers={
                    "X-PieDecision-Timings-Ms": json.dumps(timings, separators=(",", ":"))
                },
            )
        except SystemOneError as exc:
            return JSONResponse(status_code=exc.status_code, content=exc.to_body())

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


def create_systemone_fastapi_app(handler: Any) -> Any:
    """Create a FastAPI app directly from a single- or multi-model `SystemOneHandler`."""
    from fastapi import Body, FastAPI, Header
    from fastapi.responses import JSONResponse

    from piedecision.systemone import SystemOneError

    api = FastAPI(title="PieDecision System One API", version="1.3.0")

    @api.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"status": "ok", "models": [m["id"] for m in handler.list_models()]}

    @api.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {"models": handler.list_models()}

    @api.post("/v1/systemone")
    def systemone_endpoint(
        payload: dict[str, Any] = Body(...),  # noqa: B008
        authorization: str | None = Header(default=None),
    ) -> Any:
        try:
            result, timings = handler.handle_with_timings(payload, authorization=authorization)
            return JSONResponse(
                status_code=200,
                content=result,
                headers={
                    "X-PieDecision-Timings-Ms": json.dumps(timings, separators=(",", ":"))
                },
            )
        except SystemOneError as exc:
            return JSONResponse(status_code=exc.status_code, content=exc.to_body())

    return api


@dataclass(frozen=True)
class CascadePolicy:
    """Confidence & valid_mass thresholds controlling Tiny (0.8B) -> Standard (4B) escalation."""

    choice_threshold: float | None = None
    noul_t_low: float | None = None
    noul_t_high: float | None = None
    score_threshold: float | None = None
    min_valid_mass: float = 0.80

    def accepts_tiny(self, question_type: str, probs: np.ndarray, valid_mass: float) -> bool:
        """Return True iff Tiny's calibrated prediction meets the fitted policy threshold."""
        if valid_mass < self.min_valid_mass:
            return False
        if question_type == "choice":
            if self.choice_threshold is None:
                return False
            return float(np.max(probs)) >= self.choice_threshold
        if question_type == "noul":
            if self.noul_t_low is None or self.noul_t_high is None:
                return False
            p_true = float(probs[0])  # Canonical Noul order is ["true", "false"]
            return p_true <= self.noul_t_low or p_true >= self.noul_t_high
        if question_type == "score":
            if self.score_threshold is None:
                return False
            return float(np.max(probs)) >= self.score_threshold
        return False


class CascadedDecisionService:
    """Dual-tier System One service: Tiny (0.8B) fast path with selective Standard (4B) escalation."""

    def __init__(
        self,
        tiny_backend: ScoringBackend,
        standard_backend: ScoringBackend,
        *,
        policy: CascadePolicy,
        tiny_temperature_cal: float = 1.0,
        standard_temperature_cal: float = 1.0,
        observe_only: bool = True,
    ) -> None:
        if tiny_temperature_cal <= 0.0 or standard_temperature_cal <= 0.0:
            raise ValueError("Calibration temperatures must be strictly positive")
        self.tiny_backend = tiny_backend
        self.standard_backend = standard_backend
        self.policy = policy
        self.tiny_temperature_cal = float(tiny_temperature_cal)
        self.standard_temperature_cal = float(standard_temperature_cal)
        self.observe_only = observe_only

    @staticmethod
    def _build_answer(question: Any, probs: np.ndarray) -> Answer:
        if isinstance(question, ChoiceQuestion):
            return build_choice_answer(question.canonical_option_ids(), probs)
        if isinstance(question, NoulQuestion):
            return build_noul_answer(probs)
        if isinstance(question, ScoreQuestion):
            return build_score_answer(question.levels, probs)
        raise PieDecisionError(ErrorCode.INVALID_SCHEMA, f"Unsupported question type: {type(question)}")

    def decide(
        self,
        request: DecisionRequest,
        *,
        tier: str = "auto",
    ) -> tuple[DecisionResponse, dict[str, Any]]:
        """Score request via tier='standard', 'tiny', or 'auto' (Tiny -> Standard cascade)."""
        mode = tier.lower()
        if mode not in ("auto", "standard", "tiny"):
            raise PieDecisionError(
                ErrorCode.INVALID_SCHEMA,
                f"Unknown tier {tier!r}; expected 'auto', 'standard', or 'tiny'",
            )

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

        answers: dict[str, Answer] = {}
        resolved_by: dict[str, str] = {}
        valid_mass_map: dict[str, float] = {}
        tiny_score_ms = 0.0
        standard_score_ms = 0.0

        if mode == "standard":
            t_s0 = time.perf_counter()
            std_results = self.standard_backend.score_batch(rendered_prompts)
            standard_score_ms = (time.perf_counter() - t_s0) * 1000.0
            for q_key, res in zip(question_keys, std_results, strict=True):
                probs = apply_temperature(res.logp_vocab, self.standard_temperature_cal)
                answers[q_key] = self._build_answer(request.questions[q_key], probs)
                resolved_by[q_key] = "standard"
                valid_mass_map[q_key] = float(res.valid_mass)
        else:
            t_t0 = time.perf_counter()
            tiny_results = self.tiny_backend.score_batch(rendered_prompts)
            tiny_score_ms = (time.perf_counter() - t_t0) * 1000.0

            escalate_keys: list[str] = []
            escalate_prompts: list[RenderedPrompt] = []

            for q_key, rp, res in zip(question_keys, rendered_prompts, tiny_results, strict=True):
                q_obj = request.questions[q_key]
                probs_tiny = apply_temperature(res.logp_vocab, self.tiny_temperature_cal)
                accepted = mode == "tiny" or self.policy.accepts_tiny(
                    q_obj.type, probs_tiny, float(res.valid_mass)
                )
                if accepted:
                    answers[q_key] = self._build_answer(q_obj, probs_tiny)
                    resolved_by[q_key] = "tiny"
                    valid_mass_map[q_key] = float(res.valid_mass)
                else:
                    escalate_keys.append(q_key)
                    escalate_prompts.append(rp)

            if escalate_prompts:
                t_s0 = time.perf_counter()
                std_results = self.standard_backend.score_batch(escalate_prompts)
                standard_score_ms = (time.perf_counter() - t_s0) * 1000.0
                for q_key, res in zip(escalate_keys, std_results, strict=True):
                    probs_std = apply_temperature(res.logp_vocab, self.standard_temperature_cal)
                    answers[q_key] = self._build_answer(request.questions[q_key], probs_std)
                    resolved_by[q_key] = "standard"
                    valid_mass_map[q_key] = float(res.valid_mass)

        ordered_answers = {k: answers[k] for k in question_keys}
        response = DecisionResponse(answers=ordered_answers)
        validate_response_against_request(request, response)
        t_done = time.perf_counter()

        tiny_count = sum(1 for v in resolved_by.values() if v == "tiny")
        escalated_count = len(question_keys) - tiny_count
        meta = {
            "requested_tier": mode,
            "observe_only": self.observe_only,
            "tiny_temperature_cal": self.tiny_temperature_cal,
            "standard_temperature_cal": self.standard_temperature_cal,
            "resolved_by": resolved_by,
            "tiny_coverage": tiny_count / len(question_keys),
            "escalated_count": escalated_count,
            "valid_mass_by_question": valid_mass_map,
            "latency_ms": {
                "render": (t_render - t0) * 1000.0,
                "tiny_score": tiny_score_ms,
                "standard_score": standard_score_ms,
                "total": (t_done - t0) * 1000.0,
            },
        }
        return response, meta


def create_tiered_fastapi_app(service: CascadedDecisionService) -> Any:
    """Create FastAPI app exposing Standard (4B), Tiny (0.8B), and Auto Cascade via `?tier=`."""
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse

    api = FastAPI(title="PieDecision System One Tiered API", version="1.1.0")

    @api.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {
            "status": "ok",
            "tiers": ["standard", "tiny", "auto"],
            "observe_only": service.observe_only,
            "tiny_temperature_cal": service.tiny_temperature_cal,
            "standard_temperature_cal": service.standard_temperature_cal,
        }

    @api.post("/v1/decide", response_model=DecisionResponse)
    def decide_endpoint(request: DecisionRequest, tier: str = "standard") -> Any:
        try:
            response, _meta = service.decide(request, tier=tier)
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


class ThreeTierCascadedDecisionService:
    """Three-tier System One cascade: Tiny (0.8B) -> Standard (4B) -> Pro (9B)."""

    def __init__(
        self,
        tiny_backend: ScoringBackend,
        standard_backend: ScoringBackend,
        pro_backend: ScoringBackend,
        *,
        tiny_to_standard_policy: CascadePolicy,
        standard_to_pro_policy: CascadePolicy,
        tiny_temperature_cal: float = 1.0,
        standard_temperature_cal: float = 1.0,
        pro_temperature_cal: float = 1.0,
        observe_only: bool = True,
    ) -> None:
        if min(tiny_temperature_cal, standard_temperature_cal, pro_temperature_cal) <= 0.0:
            raise ValueError("All calibration temperatures must be strictly positive")
        self.tiny_backend = tiny_backend
        self.standard_backend = standard_backend
        self.pro_backend = pro_backend
        self.tiny_to_standard_policy = tiny_to_standard_policy
        self.standard_to_pro_policy = standard_to_pro_policy
        self.tiny_temperature_cal = float(tiny_temperature_cal)
        self.standard_temperature_cal = float(standard_temperature_cal)
        self.pro_temperature_cal = float(pro_temperature_cal)
        self.observe_only = observe_only

    def decide(
        self,
        request: DecisionRequest,
        *,
        tier: str = "auto",
    ) -> tuple[DecisionResponse, dict[str, Any]]:
        """Score request via tier='auto' (0.8B -> 4B -> 9B), 'tiny', 'standard', or 'pro'."""
        mode = tier.lower()
        if mode not in ("auto", "tiny", "standard", "pro"):
            raise PieDecisionError(
                ErrorCode.INVALID_SCHEMA,
                f"Unknown tier {tier!r}; expected 'auto', 'tiny', 'standard', or 'pro'",
            )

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

        answers: dict[str, Answer] = {}
        resolved_by: dict[str, str] = {}
        valid_mass_map: dict[str, float] = {}
        lat_ms = {"tiny": 0.0, "standard": 0.0, "pro": 0.0}

        if mode in ("tiny", "standard", "pro"):
            backend_map = {
                "tiny": (self.tiny_backend, self.tiny_temperature_cal),
                "standard": (self.standard_backend, self.standard_temperature_cal),
                "pro": (self.pro_backend, self.pro_temperature_cal),
            }
            be, t_cal = backend_map[mode]
            ts = time.perf_counter()
            res_list = be.score_batch(rendered_prompts)
            lat_ms[mode] = (time.perf_counter() - ts) * 1000.0
            for q_key, res in zip(question_keys, res_list, strict=True):
                probs = apply_temperature(res.logp_vocab, t_cal)
                answers[q_key] = CascadedDecisionService._build_answer(request.questions[q_key], probs)
                resolved_by[q_key] = mode
                valid_mass_map[q_key] = float(res.valid_mass)
        else:
            # Stage 1: Tiny (0.8B)
            ts = time.perf_counter()
            tiny_res = self.tiny_backend.score_batch(rendered_prompts)
            lat_ms["tiny"] = (time.perf_counter() - ts) * 1000.0
            to_std_keys: list[str] = []
            to_std_prompts: list[RenderedPrompt] = []
            for q_key, rp, res in zip(question_keys, rendered_prompts, tiny_res, strict=True):
                q_obj = request.questions[q_key]
                probs = apply_temperature(res.logp_vocab, self.tiny_temperature_cal)
                if self.tiny_to_standard_policy.accepts_tiny(q_obj.type, probs, float(res.valid_mass)):
                    answers[q_key] = CascadedDecisionService._build_answer(q_obj, probs)
                    resolved_by[q_key] = "tiny"
                    valid_mass_map[q_key] = float(res.valid_mass)
                else:
                    to_std_keys.append(q_key)
                    to_std_prompts.append(rp)

            # Stage 2: Standard (4B)
            to_pro_keys: list[str] = []
            to_pro_prompts: list[RenderedPrompt] = []
            if to_std_prompts:
                ts = time.perf_counter()
                std_res = self.standard_backend.score_batch(to_std_prompts)
                lat_ms["standard"] = (time.perf_counter() - ts) * 1000.0
                for q_key, rp, res in zip(to_std_keys, to_std_prompts, std_res, strict=True):
                    q_obj = request.questions[q_key]
                    probs = apply_temperature(res.logp_vocab, self.standard_temperature_cal)
                    if self.standard_to_pro_policy.accepts_tiny(q_obj.type, probs, float(res.valid_mass)):
                        answers[q_key] = CascadedDecisionService._build_answer(q_obj, probs)
                        resolved_by[q_key] = "standard"
                        valid_mass_map[q_key] = float(res.valid_mass)
                    else:
                        to_pro_keys.append(q_key)
                        to_pro_prompts.append(rp)

            # Stage 3: Pro (9B)
            if to_pro_prompts:
                ts = time.perf_counter()
                pro_res = self.pro_backend.score_batch(to_pro_prompts)
                lat_ms["pro"] = (time.perf_counter() - ts) * 1000.0
                for q_key, res in zip(to_pro_keys, pro_res, strict=True):
                    q_obj = request.questions[q_key]
                    probs = apply_temperature(res.logp_vocab, self.pro_temperature_cal)
                    answers[q_key] = CascadedDecisionService._build_answer(q_obj, probs)
                    resolved_by[q_key] = "pro"
                    valid_mass_map[q_key] = float(res.valid_mass)

        ordered_answers = {k: answers[k] for k in question_keys}
        response = DecisionResponse(answers=ordered_answers)
        validate_response_against_request(request, response)
        t_done = time.perf_counter()

        n_q = len(question_keys)
        meta = {
            "requested_tier": mode,
            "observe_only": self.observe_only,
            "resolved_by": resolved_by,
            "tiny_coverage": sum(1 for v in resolved_by.values() if v == "tiny") / n_q,
            "standard_coverage": sum(1 for v in resolved_by.values() if v == "standard") / n_q,
            "pro_coverage": sum(1 for v in resolved_by.values() if v == "pro") / n_q,
            "valid_mass_by_question": valid_mass_map,
            "latency_ms": {
                "render": (t_render - t0) * 1000.0,
                "tiny_score": lat_ms["tiny"],
                "standard_score": lat_ms["standard"],
                "pro_score": lat_ms["pro"],
                "total": (t_done - t0) * 1000.0,
            },
        }
        return response, meta
