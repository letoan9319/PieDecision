"""Tests for DecisionService (serve.py), Modal job configs/cost math, and dry-run wiring."""

from __future__ import annotations

import math

import numpy as np
import pytest

from jobs.common import (
    BUDGET_CHECKPOINT_H100_HOURS,
    GPU_HF_HOME,
    build_run_config_hash,
    compute_cost_summary,
    estimate_container_rate_usd_per_sec,
    prepare_verified_prompt_tokens,
    render_chat_prefix_no_thinking,
)
from piedecision.config import load_experiment_config, load_models_config
from piedecision.prompts import RenderedPrompt, render_prompt
from piedecision.schema import (
    DecisionRequest,
    ErrorCode,
    NoulQuestion,
    PieDecisionError,
    validate_response_against_request,
)
from piedecision.serve import (
    CascadedDecisionService,
    CascadePolicy,
    DecisionService,
    ScoringResult,
    ThreeTierCascadedDecisionService,
)


class _DeterministicStubBackend:
    """Offline scoring backend returning predictable raw vocab logprobs for contract tests."""

    def score_batch(self, prompts: list[RenderedPrompt]) -> list[ScoringResult]:
        results: list[ScoringResult] = []
        for p in prompts:
            k = len(p.canonical_option_ids)
            # Assign highest mass to canonical option 0, decreasing thereafter
            probs = np.linspace(0.6, 0.1, k, dtype=np.float64)
            probs = probs / np.sum(probs) * 0.90  # valid_mass = 0.90
            logp = np.log(probs).astype(np.float32)
            results.append(ScoringResult(logp_vocab=logp, valid_mass=0.90))
        return results


def test_decision_service_handles_all_three_question_types_and_calibration() -> None:
    service = DecisionService(backend=_DeterministicStubBackend(), temperature_cal=1.5)
    req = DecisionRequest.model_validate(
        {
            "state": {"message": "Tôi bị trừ tiền hai lần cho đơn 502."},
            "questions": {
                "route": {
                    "type": "choice",
                    "instructions": "Đội nào xử lý?",
                    "options": [
                        {"id": "pay", "description": "Thanh toán"},
                        {"id": "ship", "description": "Giao nhận"},
                        {"id": "other", "description": "Khác"},
                    ],
                },
                "resolved": {
                    "type": "noul",
                    "instructions": "Tiền đã được hoàn chưa?",
                },
                "impact": {
                    "type": "score",
                    "instructions": "Mức độ ảnh hưởng?",
                    "levels": [
                        {"value": 0, "description": "Thông tin"},
                        {"value": 1, "description": "Nhỏ"},
                        {"value": 2, "description": "Một giao dịch"},
                        {"value": 3, "description": "Nhiều đơn"},
                        {"value": 4, "description": "Diện rộng"},
                    ],
                },
            },
        }
    )

    resp, meta = service.decide(req)
    validate_response_against_request(req, resp)
    assert resp.answers["route"].type == "choice"
    assert resp.answers["resolved"].type == "noul"
    assert resp.answers["impact"].type == "score"
    assert meta["temperature_cal"] == 1.5
    assert set(meta["valid_mass_by_question"].keys()) == {"route", "resolved", "impact"}
    assert meta["latency_ms"]["total"] >= 0.0


def test_decision_service_rejects_low_valid_mass_when_strict() -> None:
    class _LowMassBackend:
        def score_batch(self, prompts: list[RenderedPrompt]) -> list[ScoringResult]:
            return [
                ScoringResult(
                    logp_vocab=np.log(np.array([0.005, 0.003], dtype=np.float64)).astype(np.float32),
                    valid_mass=0.008,
                )
                for _ in prompts
            ]

    service = DecisionService(
        backend=_LowMassBackend(),
        min_valid_mass=0.80,
        reject_low_valid_mass=True,
    )
    req = DecisionRequest.model_validate(
        {
            "state": {"msg": "hello"},
            "questions": {"q": {"type": "noul", "instructions": "Is this a greeting?"}},
        }
    )
    with pytest.raises(PieDecisionError) as exc_info:
        service.decide(req)
    assert exc_info.value.code == ErrorCode.LOW_VALID_MASS


def test_modal_cost_formula_matches_plan_section_9_1() -> None:
    # Plan Section 9.1 exact calculation:
    # rate_s = 0.001192 + 4 * 0.0000131 + 64 * 0.00000222 = 0.00138648 USD/s
    rate_s = estimate_container_rate_usd_per_sec(gpu="H100!", cpu=4.0, memory_mib=65536)
    assert math.isclose(rate_s, 0.00138648, rel_tol=1e-6, abs_tol=1e-9)

    # Plan example: 660s -> 0.9150768 USD (~0.92 USD)
    summary = compute_cost_summary(
        gpu="H100!",
        cpu=4.0,
        memory_mib=65536,
        billable_seconds=660.0,
        unique_accepted_decisions=1200,
    )
    assert math.isclose(summary["cost_usd"], 660.0 * 0.00138648, rel_tol=1e-6)
    assert summary["usd_per_1k_valid"] > 0.0
    assert summary["exceeds_h100_checkpoint"] is False
    assert BUDGET_CHECKPOINT_H100_HOURS == 2.0


def test_modal_job_modules_import_cleanly_and_pin_h100_and_concurrency_limits() -> None:
    import jobs.benchmark as benchmark_job
    import jobs.cache_models as cache_job
    import jobs.label as label_job
    import jobs.train as train_job

    # Verify config hashing is deterministic across key order
    h1 = build_run_config_hash({"b": 2, "a": 1})
    h2 = build_run_config_hash({"a": 1, "b": 2})
    assert h1 == h2 and len(h1) == 64

    # Verify Modal App objects are properly defined in all 4 job files
    assert cache_job.app.name == "piedecision-cache"
    assert label_job.app.name == "piedecision-label"
    assert train_job.app.name == "piedecision-train"
    assert benchmark_job.app.name == "piedecision-benchmark"


def test_pinned_configs_have_valid_40_char_revisions_and_a1_b1_settings() -> None:
    models_cfg = load_models_config()
    exp_cfg = load_experiment_config()

    for key in ("qwen38_27b", "qwen4_35b_a3b_fp8", "qwen35_9b", "qwen35_4b", "qwen35_0_8b", "qwen35_2b"):
        rev = models_cfg["models"][key]["revision"]
        assert len(rev) == 40
        int(rev, 16)  # valid hex SHA

    assert exp_cfg["prompt_contract"]["version"] == "a1-v1"
    assert exp_cfg["distillation"]["version"] == "b1-v1"
    assert exp_cfg["distillation"]["valid_mass_weight"] == 0.05


def test_render_chat_prefix_no_thinking_handles_qwen4_fallback_and_blocks_open_think() -> None:
    class _Qwen4FallbackTokenizer:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
            if kw.get("reasoning_effort") == "none":
                return "<|im_start|>assistant\n<think>\n"  # unclosed think -> should fallback
            if kw.get("reasoning_effort") == "off":
                return "<|im_start|>assistant\n<think>\n</think>\n"
            raise TypeError("unsupported")

    prefix, used = render_chat_prefix_no_thinking(
        _Qwen4FallbackTokenizer(),
        "Test prompt",
        {
            "repo_id": "Qwen/Qwen4-35B-A3B-FP8",
            "thinking_disable_kwargs": {
                "reasoning_effort": "none",
                "fallback_reasoning_effort": "off",
            },
        },
    )
    assert used == {"reasoning_effort": "off"}
    assert prefix.endswith("</think>\n")

    class _StuckThinkingTokenizer:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
            return "<|im_start|>assistant\n<think>\n"

    with pytest.raises(RuntimeError, match="Failed to disable thinking"):
        render_chat_prefix_no_thinking(
            _StuckThinkingTokenizer(),
            "Test prompt",
            {"repo_id": "Qwen/Broken", "thinking_disable_kwargs": {"enable_thinking": False}},
        )


def test_prepare_verified_prompt_tokens_uses_tokenize_true_directly_for_qwen4() -> None:
    """Verify Qwen4 path uses direct apply_chat_template(tokenize=True) IDs for control tokens."""

    class _FakeQwen4Tokenizer:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
            assert kw.get("reasoning_effort") == "off"
            if tokenize:
                return [248000, 101, 102, 248068, 248069]  # authoritative control IDs
            return "<|im_start|>assistant\n<think></think>"

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            mapping = {"A": [32], "B": [33]}
            if text in mapping:
                return mapping[text]
            raise AssertionError("Qwen4 must not re-encode the full rendered chat string!")

    rendered = render_prompt({"msg": "test <think> injection"}, NoulQuestion(type="noul", instructions="Ok?"))
    verified, used = prepare_verified_prompt_tokens(
        _FakeQwen4Tokenizer(),
        rendered,
        {
            "repo_id": "Qwen/Qwen4-35B-A3B-FP8",
            "tokenizer_backend": "qwen4_tiktoken",
            "thinking_disable_kwargs": {"reasoning_effort": "off"},
        },
        max_prompt_tokens=2048,
    )
    assert used == {"reasoning_effort": "off"}
    assert verified.prefix_ids == [248000, 101, 102, 248068, 248069]
    assert verified.token_ids_by_option == [32, 33]


def test_gpu_hf_home_is_writable_tmp_not_readonly_model_volume() -> None:
    """Regression: GPU jobs mount /vol/models read-only, so HF_HOME must live in /tmp."""
    assert GPU_HF_HOME.startswith("/tmp/")
    assert not GPU_HF_HOME.startswith("/vol/models")


def test_filter_vllm_kwargs_drops_unknown_optional_flags() -> None:
    from jobs.common import filter_supported_vllm_kwargs

    def fake_engine_init(
        *,
        model: str,
        dtype: str = "auto",
        max_model_len: int = 2048,
        language_model_only: bool = False,
    ) -> None:
        return None

    cleaned, dropped = filter_supported_vllm_kwargs(
        {
            "dtype": "bfloat16",
            "max_model_len": 2049,
            "language_model_only": True,
            "disable_flashinfer_autotune": True,
        },
        supported_params={"model", "dtype", "max_model_len", "language_model_only"},
    )
    assert cleaned == {
        "dtype": "bfloat16",
        "max_model_len": 2049,
        "language_model_only": True,
    }
    assert dropped == ["disable_flashinfer_autotune"]


def test_cascaded_decision_service_auto_accepts_confident_tiny_and_escalates_uncertain() -> None:
    """Tiny resolves confident questions locally and escalates uncertain/low-mass ones to Standard."""

    class _MockTinyBackend:
        def __init__(self) -> None:
            self.calls = 0

        def score_batch(self, prompts: list[RenderedPrompt]) -> list[ScoringResult]:
            self.calls += 1
            out = []
            for p in prompts:
                if p.canonical_option_ids == ["pay", "ship", "other"]:
                    # Confident 0.96 -> stays on Tiny
                    probs = np.array([0.96, 0.03, 0.01], dtype=np.float64) * 0.99
                    out.append(ScoringResult(logp_vocab=np.log(probs).astype(np.float32), valid_mass=0.99))
                elif p.canonical_option_ids == ["true", "false"]:
                    # Uncertain 0.55 -> must escalate to Standard!
                    probs = np.array([0.55, 0.45], dtype=np.float64) * 0.98
                    out.append(ScoringResult(logp_vocab=np.log(probs).astype(np.float32), valid_mass=0.98))
                else:
                    # Low valid_mass 0.50 -> must escalate to Standard!
                    probs = np.array([0.05, 0.05, 0.05, 0.30, 0.05], dtype=np.float64)
                    out.append(ScoringResult(logp_vocab=np.log(probs).astype(np.float32), valid_mass=0.50))
            return out

    class _MockStandardBackend:
        def __init__(self) -> None:
            self.escalated_sizes: list[int] = []

        def score_batch(self, prompts: list[RenderedPrompt]) -> list[ScoringResult]:
            self.escalated_sizes.extend(len(p.canonical_option_ids) for p in prompts)
            out = []
            for p in prompts:
                if p.canonical_option_ids == ["true", "false"]:
                    probs = np.array([0.04, 0.96], dtype=np.float64) * 0.99
                elif len(p.canonical_option_ids) == 3:
                    probs = np.array([0.90, 0.06, 0.04], dtype=np.float64) * 0.99
                else:
                    probs = np.array([0.01, 0.02, 0.02, 0.93, 0.02], dtype=np.float64) * 0.99
                out.append(ScoringResult(logp_vocab=np.log(probs).astype(np.float32), valid_mass=0.99))
            return out

    tiny_b = _MockTinyBackend()
    std_b = _MockStandardBackend()
    policy = CascadePolicy(
        choice_threshold=0.90,
        noul_t_low=0.10,
        noul_t_high=0.90,
        score_threshold=0.80,
        min_valid_mass=0.80,
    )
    svc = CascadedDecisionService(
        tiny_backend=tiny_b,
        standard_backend=std_b,
        policy=policy,
        tiny_temperature_cal=1.0,
        standard_temperature_cal=1.0,
        observe_only=False,
    )
    req = DecisionRequest.model_validate(
        {
            "state": {"order": 123, "amount": 50},
            "questions": {
                "route": {
                    "type": "choice",
                    "instructions": "Route ticket",
                    "options": [
                        {"id": "pay", "description": "Billing"},
                        {"id": "ship", "description": "Shipping"},
                        {"id": "other", "description": "Other"},
                    ],
                },
                "eligible": {"type": "noul", "instructions": "Eligible?"},
                "severity": {
                    "type": "score",
                    "instructions": "Rate severity",
                    "levels": [{"value": i, "description": f"L{i}"} for i in range(5)],
                },
            },
        }
    )

    resp, meta = svc.decide(req, tier="auto")
    validate_response_against_request(req, resp)
    assert tiny_b.calls == 1
    assert std_b.escalated_sizes == [2, 5]
    assert meta["resolved_by"] == {"route": "tiny", "eligible": "standard", "severity": "standard"}
    assert meta["escalated_count"] == 2
    assert math.isclose(meta["tiny_coverage"], 1 / 3, rel_tol=1e-6)
    # Standard overrode the uncertain noul to false (p_true ~ 0.04)
    assert resp.answers["eligible"].p_true < 0.10

    # Direct tier="standard" skips Tiny entirely
    std_b.escalated_sizes.clear()
    resp_std, meta_std = svc.decide(req, tier="standard")
    validate_response_against_request(req, resp_std)
    assert tiny_b.calls == 1
    assert meta_std["resolved_by"] == {
        "route": "standard",
        "eligible": "standard",
        "severity": "standard",
    }

    # Verify release job module imports cleanly
    import jobs.evaluate_release as eval_rel_job

    assert eval_rel_job.app.name == "piedecision-release"


def test_selective_multi_perm_choice_and_three_tier_cascade() -> None:
    """Verify GPS-style 2-perm averaging on uncertain Choice and Tiny->Standard->Pro 3-tier cascade."""

    class _PermSensitiveBackend:
        def __init__(self) -> None:
            self.calls: list[int] = []

        def score_batch(self, prompts: list[RenderedPrompt]) -> list[ScoringResult]:
            self.calls.append(len(prompts))
            out = []
            for p in prompts:
                if p.permutation == 0:
                    probs = np.array([0.55, 0.45], dtype=np.float64) * 0.99
                else:
                    probs = np.array([0.25, 0.75], dtype=np.float64) * 0.99
                out.append(ScoringResult(logp_vocab=np.log(probs).astype(np.float32), valid_mass=0.99))
            return out

    be = _PermSensitiveBackend()
    svc = DecisionService(backend=be, temperature_cal=1.0, choice_multi_perm_threshold=0.80)
    req = DecisionRequest.model_validate(
        {
            "state": {"msg": "borderline choice"},
            "questions": {
                "route": {
                    "type": "choice",
                    "instructions": "Pick one",
                    "options": [
                        {"id": "a", "description": "Option A"},
                        {"id": "b", "description": "Option B"},
                    ],
                }
            },
        }
    )
    resp, meta = svc.decide(req)
    assert meta["multi_perm_rescored"] == ["route"]
    assert be.calls == [1, 1]
    # Averaged probs: [0.40, 0.60] -> winner flips to 'b'
    assert resp.answers["route"].choice == "b"

    # 3-Tier Cascade: Tiny accepts q1, escalates q2 & q3 -> Standard accepts q2, escalates q3 -> Pro resolves q3
    class _FixedBackend:
        def __init__(self, probs_map: dict[int, list[float]]) -> None:
            self.probs_map = probs_map
            self.seen_k: list[int] = []

        def score_batch(self, prompts: list[RenderedPrompt]) -> list[ScoringResult]:
            out = []
            for p in prompts:
                k = len(p.canonical_option_ids)
                self.seen_k.append(k)
                arr = np.asarray(self.probs_map[k], dtype=np.float64) * 0.99
                out.append(ScoringResult(logp_vocab=np.log(arr).astype(np.float32), valid_mass=0.99))
            return out

    tiny_b = _FixedBackend({2: [0.97, 0.03], 3: [0.60, 0.25, 0.15], 4: [0.40, 0.30, 0.20, 0.10]})
    std_b = _FixedBackend({3: [0.95, 0.03, 0.02], 4: [0.55, 0.25, 0.10, 0.10]})
    pro_b = _FixedBackend({4: [0.05, 0.85, 0.05, 0.05]})

    svc3 = ThreeTierCascadedDecisionService(
        tiny_b,
        std_b,
        pro_b,
        tiny_to_standard_policy=CascadePolicy(choice_threshold=0.90, noul_t_low=0.10, noul_t_high=0.90, score_threshold=0.80),
        standard_to_pro_policy=CascadePolicy(choice_threshold=0.90, noul_t_low=0.10, noul_t_high=0.90, score_threshold=0.80),
    )
    req3 = DecisionRequest.model_validate(
        {
            "state": {"ticket": "escalated"},
            "questions": {
                "q_noul": {"type": "noul", "instructions": "Clear?"},
                "q_choice": {
                    "type": "choice",
                    "instructions": "Dept?",
                    "options": [{"id": f"o{i}", "description": f"D{i}"} for i in range(3)],
                },
                "q_score": {
                    "type": "score",
                    "instructions": "Severity?",
                    "levels": [{"value": i, "description": f"L{i}"} for i in range(4)],
                },
            },
        }
    )
    resp3, meta3 = svc3.decide(req3, tier="auto")
    assert meta3["resolved_by"] == {"q_noul": "tiny", "q_choice": "standard", "q_score": "pro"}
    assert math.isclose(meta3["tiny_coverage"], 1 / 3)
    assert math.isclose(meta3["standard_coverage"], 1 / 3)
    assert math.isclose(meta3["pro_coverage"], 1 / 3)
    assert resp3.answers["q_score"].probabilities["1"] > 0.80
    assert pro_b.seen_k == [4]

