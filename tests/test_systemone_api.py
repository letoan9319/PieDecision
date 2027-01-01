"""Tests for TypeSafe/JevBench POST /v1/systemone wire protocol, HTTP server, and HF model cards."""

from __future__ import annotations

import math
from typing import Any

import httpx
import numpy as np
import pytest

from piedecision.prompts import RenderedPrompt
from piedecision.serve import DecisionService, ScoringResult
from piedecision.systemone import (
    SystemOneError,
    SystemOneHandler,
    render_systemone_prompt,
    start_stdlib_systemone_server,
)


class _HashDeterministicBackend:
    """Deterministic backend scoring options strictly from each prompt's own text (BAT-pure)."""

    def __init__(self, *, bias_first: float = 1.2, valid_mass: float = 0.99) -> None:
        self.bias_first = bias_first
        self.valid_mass = valid_mass
        self.batch_sizes: list[int] = []

    def score_batch(self, prompts: list[RenderedPrompt]) -> list[ScoringResult]:
        self.batch_sizes.append(len(prompts))
        out: list[ScoringResult] = []
        for rp in prompts:
            k = len(rp.canonical_option_ids)
            logits = np.zeros(k, dtype=np.float64)
            logits[0] = self.bias_first
            lse = float(np.logaddexp.reduce(logits))
            logp = (logits - lse + math.log(self.valid_mass)).astype(np.float32)
            out.append(ScoringResult(logp_vocab=logp, valid_mass=self.valid_mass))
        return out


def test_systemone_http_passes_official_jevbench_check_and_examples_eval() -> None:
    """Live HTTP POST /v1/systemone passes real jevbench.check() and jevbench.evaluate(examples)."""
    jb = pytest.importorskip("jevbench")
    backend = _HashDeterministicBackend(bias_first=1.4)
    svc = DecisionService(backend=backend, temperature_cal=1.0)
    handler = SystemOneHandler(svc, default_model_name="piedecision-4b-v1.3")

    server, thread, base_url = start_stdlib_systemone_server(handler, host="127.0.0.1", port=0)
    try:
        health = httpx.get(f"{base_url}/healthz", timeout=5.0)
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        models_resp = httpx.get(f"{base_url}/v1/models", timeout=5.0)
        assert models_resp.status_code == 200
        assert models_resp.json()["models"][0]["id"] == "piedecision-4b-v1.3"

        model = jb.systemone(f"{base_url}/v1/systemone", model="piedecision-4b-v1.3")
        chk = jb.check(model)
        assert chk["model"].startswith("systemone:piedecision-4b-v1.3@")
        assert set(chk["questions"].keys()) == {"noul", "choice", "score"}

        report = jb.evaluate(model, suite="examples", cache=None, bootstrap=0, progress=False)
        assert report.dimensions["BAT"] == pytest.approx(1.0)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_systemone_supports_more_than_eight_questions_and_more_than_eight_options() -> None:
    """POST /v1/systemone handles >8 questions in one batch and 9..26 choice/score options."""
    backend = _HashDeterministicBackend(bias_first=0.9)
    svc = DecisionService(backend=backend, temperature_cal=1.0)
    handler = SystemOneHandler(svc, default_model_name="piedecision-0.8b-v1.3")

    questions: dict[str, Any] = {
        f"n_{i}": {"type": "noul", "instructions": f"Is fact {i} true?", "criteria": None}
        for i in range(10)
    }
    questions["big_choice"] = {
        "type": "choice",
        "instructions": "Select department",
        "criteria": {f"dept_{i}": f"Department {i}" for i in range(12)},
    }
    questions["big_score"] = {
        "type": "score",
        "instructions": "Rate from 0 to 9",
        "criteria": [f"Level {i}" for i in range(10)],
    }

    resp = handler.handle(
        {
            "model": "piedecision-0.8b-v1.3",
            "state": "Free-form text state with 12 options.",
            "questions": questions,
        }
    )
    assert resp["model"] == "piedecision-0.8b-v1.3"
    assert len(resp["answers"]) == 12
    # Scored in a single batched backend call for maximal prefix caching
    assert backend.batch_sizes == [12]
    assert list(resp["answers"]["big_choice"]["probabilities"].keys()) == [
        f"dept_{i}" for i in range(12)
    ]
    assert list(resp["answers"]["big_score"]["probabilities"].keys()) == [str(i) for i in range(10)]
    assert math.isclose(sum(resp["answers"]["big_choice"]["probabilities"].values()), 1.0, abs_tol=1e-6)
    assert math.isclose(sum(resp["answers"]["big_score"]["probabilities"].values()), 1.0, abs_tol=1e-6)


def test_render_systemone_prompt_matches_render_jevbench_prompt_for_k_le_8() -> None:
    """Prompt rendering for K<=8 is byte-for-byte identical to render_jevbench_prompt."""
    from piedecision.jevbench_eval import render_jevbench_prompt

    state = {"ticket": 99, "text": "Refund requested"}
    for q in (
        {"type": "noul", "instructions": "Refund requested?"},
        {"type": "choice", "instructions": "Team?", "criteria": {"b": "Billing", "s": "Support"}},
        {"type": "score", "instructions": "Urgency?", "criteria": ["Low", "Med", "High"]},
    ):
        rp_so = render_systemone_prompt(state, q, question_key="q1")
        rp_jb = render_jevbench_prompt(state, q, question_key="q1")
        assert rp_so.user_prompt == rp_jb.user_prompt
        assert rp_so.prompt_hash == rp_jb.prompt_hash
        assert rp_so.codes_by_option == rp_jb.codes_by_option


def test_systemone_validation_auth_and_multimodel_routing() -> None:
    """Rejects malformed payloads (422), enforces optional Bearer auth (401), routes multi-model (404)."""
    svc_tiny = DecisionService(_HashDeterministicBackend(bias_first=0.2), temperature_cal=1.0)
    svc_base = DecisionService(_HashDeterministicBackend(bias_first=2.5), temperature_cal=1.0)
    handler = SystemOneHandler(
        {"piedecision-0.8b-v1.3": svc_tiny, "piedecision-4b-v1.3": svc_base},
        api_key="secret-token",
    )

    valid_payload = {
        "model": "piedecision-4b-v1.3",
        "state": {"msg": "ok"},
        "questions": {"q1": {"type": "noul", "instructions": "Is ok?", "criteria": {}}},
    }

    with pytest.raises(SystemOneError) as exc_unauth:
        handler.handle(valid_payload)
    assert exc_unauth.value.status_code == 401

    with pytest.raises(SystemOneError) as exc_bad_auth:
        handler.handle(valid_payload, authorization="Bearer wrong")
    assert exc_bad_auth.value.status_code == 401

    ans_base = handler.handle(valid_payload, authorization="Bearer secret-token")
    ans_tiny = handler.handle(
        {**valid_payload, "model": "piedecision-0.8b-v1.3"},
        authorization="Bearer secret-token",
    )
    assert ans_base["answers"]["q1"]["noul"] > ans_tiny["answers"]["q1"]["noul"]

    with pytest.raises(SystemOneError) as exc_unknown:
        handler.handle(
            {**valid_payload, "model": "nonexistent"},
            authorization="Bearer secret-token",
        )
    assert exc_unknown.value.status_code == 404

    # Invalid payloads -> 422
    bad_payloads = [
        {"model": "piedecision-4b-v1.3", "state": "ok", "questions": {}},
        {
            "model": "piedecision-4b-v1.3",
            "state": float("nan"),
            "questions": {"q1": {"type": "noul", "instructions": "x"}},
        },
        {
            "model": "piedecision-4b-v1.3",
            "state": "ok",
            "questions": {"q1": {"type": "noul", "instructions": "x", "criteria": 123}},
        },
        {
            "model": "piedecision-4b-v1.3",
            "state": "ok",
            "questions": {"q1": {"type": "noul", "instructions": "x", "criteria": {"true": 123}}},
        },
        {
            "model": "piedecision-4b-v1.3",
            "state": "ok",
            "questions": {"q1": {"type": "choice", "instructions": "x", "criteria": {"only": "one"}}},
        },
    ]
    for bad in bad_payloads:
        with pytest.raises(SystemOneError) as exc_bad:
            handler.handle(bad, authorization="Bearer secret-token")
        assert exc_bad.value.status_code == 422


def test_serve_systemone_cli_parsing_and_default_model_name() -> None:
    from scripts.serve_systemone import derive_default_model_name, parse_args

    assert derive_default_model_name("letoan9319/PieDecision-4B-v1.3") == "piedecision-4b-v1.3"
    assert (
        derive_default_model_name("/content/drive/MyDrive/PieDecision/merged/tiny_0_8b_v1_3")
        == "tiny_0_8b_v1_3"
    )
    args = parse_args(
        [
            "--model",
            "letoan9319/PieDecision-0.8B-v1.3",
            "--backend",
            "vllm",
            "--port",
            "8080",
            "--temperature-cal",
            "1.0",
        ]
    )
    assert args.model == "letoan9319/PieDecision-0.8B-v1.3"
    assert args.backend == "vllm"
    assert args.port == 8080
    assert args.temperature_cal == 1.0


def test_publish_hf_generates_valid_model_card_for_tiny_and_standard(tmp_path: Any) -> None:
    from scripts.publish_hf import build_hf_model_card, publish_model_dir

    model_dir = tmp_path / "standard_4b_v1_3"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type": "qwen3_5"}', encoding="utf-8")

    card = build_hf_model_card(
        tier="standard_4b",
        repo_id="letoan9319/PieDecision-4B-v1.3",
        served_model_name="piedecision-4b-v1.3",
        github_url="https://github.com/letoan9319/PieDecision",
    )
    assert "license: apache-2.0" in card
    assert "base_model: Qwen/Qwen3.5-4B" in card
    assert "POST /v1/systemone" in card
    assert "jevbench check" in card
    assert "82.02" in card
    assert "82.69" in card

    res = publish_model_dir(
        model_dir=model_dir,
        repo_id="letoan9319/PieDecision-4B-v1.3",
        tier="standard_4b",
        served_model_name="piedecision-4b-v1.3",
        dry_run=True,
    )
    assert res["dry_run"] is True
    assert (model_dir / "README.md").exists()
    assert "PieDecision-4B-v1.3" in (model_dir / "README.md").read_text(encoding="utf-8")


def test_publish_hf_supports_piedecision_2_pointer_layout_and_summary_override(tmp_path: Any) -> None:
    import json

    from scripts.publish_hf import build_hf_model_card, publish_model_dir

    ptr_dir = tmp_path / "v2_pointer_qwen3_5_2b"
    (ptr_dir / "backbone").mkdir(parents=True)
    (ptr_dir / "pointer_config.json").write_text('{"architecture": "PieDecisionPointerModel"}', encoding="utf-8")
    (ptr_dir / "pointer_head.safetensors").write_bytes(b"stub")
    (ptr_dir / "backbone" / "config.json").write_text('{"model_type": "qwen3_5_text"}', encoding="utf-8")

    jb_sum = tmp_path / "jb_summary.json"
    jb_sum.write_text(
        json.dumps(
            {
                "suites": {
                    "jevbench-240": {
                        "overall": 0.791712,
                        "dimensions": {
                            "REP": 0.8031,
                            "BAT": 1.0,
                            "MEA": 0.4941,
                            "LOG": 0.8058,
                            "CHO": 0.8556,
                        },
                        "gold": {"accuracy": 0.8653, "brier": 0.1798},
                    },
                    "jevbench-mini": {"overall": 0.7941},
                }
            }
        ),
        encoding="utf-8",
    )

    card = build_hf_model_card(
        tier="v2_2b",
        repo_id="letoan9319/PieDecision-2-2B",
        jevbench_report=jb_sum,
    )
    assert "PieDecision 2 2B (`letoan9319/PieDecision-2-2B`)" in card
    assert "base_model: Qwen/Qwen3.5-2B" in card
    assert "--backend pointer" in card
    assert "PointerScoringBackend.from_pretrained" in card
    assert "79.17" in card
    assert "85.56" in card
    assert "86.53%" in card
    assert "81.29%" in card

    res = publish_model_dir(
        model_dir=ptr_dir,
        repo_id="",  # verifies default_repo_id -> letoan9319/PieDecision-2-2B
        tier="v2_2b",
        jevbench_report=jb_sum,
        dry_run=True,
    )
    assert res["dry_run"] is True
    assert res["layout"] == "v2_pointer"
    assert res["repo_id"] == "letoan9319/PieDecision-2-2B"
    assert (ptr_dir / "README.md").is_file()



def test_serve_fastapi_systemone_endpoint_does_not_use_unresolved_local_request_type() -> None:
    """Regression: under `from __future__ import annotations`, local `Request` fails FastAPI DI."""
    import inspect

    from piedecision import serve

    src_app = inspect.getsource(serve.create_fastapi_app)
    src_so = inspect.getsource(serve.create_systemone_fastapi_app)
    assert "request: Request" not in src_app
    assert "request: Request" not in src_so
    assert "payload: dict[str, Any] = Body(...)" in src_app
    assert "payload: dict[str, Any] = Body(...)" in src_so


def test_systemone_accepts_and_renders_noul_with_criteria_for_a1_and_pointer() -> None:
    """Regression: Benchmark Heaven sends TypeSafe noul questions with optional criteria rubrics."""
    from piedecision.pointer_prompts import render_systemone_pointer_prompt

    svc = DecisionService(_HashDeterministicBackend(bias_first=1.5), temperature_cal=1.0)
    handler = SystemOneHandler(svc, default_model_name="piedecision-4b-v1.3")

    payload = {
        "model": "piedecision-4b-v1.3",
        "state": "I have asked three times now. Can I talk to a real person?",
        "questions": {
            "tf_dict": {
                "type": "noul",
                "instructions": "Has the customer contacted support before?",
                "criteria": {
                    "true": "Mentions a prior attempt or ticket",
                    "false": "No sign of any previous contact",
                },
            },
            "yn_dict": {
                "type": "noul",
                "instructions": "Is the customer asking for a human?",
                "criteria": {
                    "Yes": "Requests a human agent",
                    "No": "Does not request a human agent",
                },
            },
            "str_rubric": {
                "type": "noul",
                "instructions": "Is the customer frustrated?",
                "criteria": "True if the message expresses repeated frustration.",
            },
            "empty_criteria": {
                "type": "noul",
                "instructions": "Is this English?",
                "criteria": "",
            },
        },
    }
    resp = handler.handle(payload)
    assert set(resp["answers"].keys()) == {"tf_dict", "yn_dict", "str_rubric", "empty_criteria"}
    for key in resp["answers"]:
        assert resp["answers"][key]["type"] == "noul"
        assert 0.0 <= resp["answers"][key]["noul"] <= 1.0

    rp_tf = render_systemone_prompt(payload["state"], payload["questions"]["tf_dict"])
    assert "A. Mentions a prior attempt or ticket" in rp_tf.user_prompt
    assert "B. No sign of any previous contact" in rp_tf.user_prompt

    rp_yn = render_systemone_prompt(payload["state"], payload["questions"]["yn_dict"])
    assert "A. Requests a human agent" in rp_yn.user_prompt
    assert "B. Does not request a human agent" in rp_yn.user_prompt

    rp_str = render_systemone_prompt(payload["state"], payload["questions"]["str_rubric"])
    assert "True if the message expresses repeated frustration." in rp_str.user_prompt

    pp_tf = render_systemone_pointer_prompt(payload["state"], payload["questions"]["tf_dict"])
    assert pp_tf.displayed_option_descriptions == [
        "Mentions a prior attempt or ticket",
        "No sign of any previous contact",
    ]



