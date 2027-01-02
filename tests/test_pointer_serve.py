"""Tests for PointerScoringBackend and p2-v1 wiring in /v1/systemone, /v1/decide, and CLI."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import httpx
import numpy as np
import pytest
import torch
from transformers import Qwen2Config, Qwen2Model

from piedecision.pointer_model import PieDecisionPointerConfig, PieDecisionPointerModel
from piedecision.pointer_prompts import (
    POINTER_PROMPT_VERSION,
    render_pointer_prompt,
)
from piedecision.pointer_serve import PointerScoringBackend
from piedecision.prompts import RenderedPrompt
from piedecision.schema import (
    ChoiceOption,
    ChoiceQuestion,
    DecisionRequest,
    ErrorCode,
    NoulQuestion,
    ScoreLevel,
    ScoreQuestion,
)
from piedecision.serve import DecisionService, ScoringResult
from piedecision.systemone import (
    MAX_POINTER_SYSTEMONE_OPTIONS,
    SystemOneError,
    SystemOneHandler,
    start_stdlib_systemone_server,
)


class _BoundedStubTokenizer:
    """Deterministic offline tokenizer stub whose token IDs always stay within [0, vocab_size)."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = int(vocab_size)
        self.pad_token_id = 0
        self.eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        ids: list[int] = []
        for tok in text.split():
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest()
            tid = 2 + (int.from_bytes(digest, "little") % (self.vocab_size - 2))
            ids.append(tid)
        return ids

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs: Any,
    ) -> str:
        _ = kwargs
        assert tokenize is False
        assert add_generation_prompt is True
        content = messages[0]["content"]
        return f"<|im_start|>user\n {content} <|im_end|>\n<|im_start|>assistant\n"


def _make_tiny_pointer_backend(
    *,
    max_prompt_tokens: int = 16384,
    batch_size: int = 8,
    max_batch_tokens: int = 16384,
    truncate_state: bool = False,
    seed: int = 123,
) -> PointerScoringBackend:
    torch.manual_seed(seed)
    vocab_size = 256
    cfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    backbone = Qwen2Model(cfg)
    p_cfg = PieDecisionPointerConfig(
        base_model="tiny-qwen2",
        hidden_size=32,
        proj_dim=16,
        residual_dim=16,
        max_prompt_tokens=max_prompt_tokens,
        train_mode="full",
    )
    model = PieDecisionPointerModel(backbone=backbone, config=p_cfg)
    tok = _BoundedStubTokenizer(vocab_size=vocab_size)
    model.head.init_markers_from_embeddings(model.get_embed_tokens(), tok)
    model.eval()
    return PointerScoringBackend(
        model=model,
        tokenizer=tok,
        max_prompt_tokens=max_prompt_tokens,
        batch_size=batch_size,
        max_batch_tokens=max_batch_tokens,
        truncate_state=truncate_state,
    )


class _DummyA1Backend:
    """Minimal a1-v1 backend for testing K<=26 vs K>26 behavior."""

    def score_batch(self, prompts: list[RenderedPrompt]) -> list[ScoringResult]:
        out: list[ScoringResult] = []
        for rp in prompts:
            k = len(rp.canonical_option_ids)
            logp = np.full(k, -math.log(k), dtype=np.float32)
            out.append(ScoringResult(logp_vocab=logp, valid_mass=1.0))
        return out


def test_pointer_scoring_backend_returns_calibrated_canonical_logp_and_valid_mass_one() -> None:
    backend = _make_tiny_pointer_backend(batch_size=4)
    assert backend.prompt_format == POINTER_PROMPT_VERSION == "p2-v1"

    state = {"ticket_id": 42, "text": "Customer requests refund for duplicate charge."}
    q_noul = NoulQuestion(type="noul", instructions="Is this a refund request?")
    q_choice = ChoiceQuestion(
        type="choice",
        instructions="Select department",
        options=[
            ChoiceOption(id="billing", description="Billing and invoices"),
            ChoiceOption(id="shipping", description="Shipping and delivery"),
            ChoiceOption(id="support", description="General support"),
        ],
    )
    q_score = ScoreQuestion(
        type="score",
        instructions="Rate urgency",
        levels=[
            ScoreLevel(value=0, description="Low"),
            ScoreLevel(value=1, description="Medium"),
            ScoreLevel(value=2, description="High"),
            ScoreLevel(value=3, description="Critical"),
        ],
    )

    prompts = [
        render_pointer_prompt(state, q_noul, permutation=0, sample_id="q1"),
        render_pointer_prompt(state, q_choice, permutation=0, sample_id="q2"),
        render_pointer_prompt(state, q_score, permutation=0, sample_id="q3"),
    ]

    batched = backend.score_pointer_batch(prompts)
    assert len(batched) == 3

    expected_ks = [2, 3, 4]
    for res, k in zip(batched, expected_ks, strict=True):
        assert res.valid_mass == pytest.approx(1.0)
        assert res.logp_vocab.dtype == np.float32
        assert res.logp_vocab.shape == (k,)
        probs = np.exp(res.logp_vocab.astype(np.float64))
        assert float(probs.sum()) == pytest.approx(1.0, abs=1e-5)

    # Batching invariance (BAT = 1.0): individual scoring matches batched scoring
    singles = [backend.score_pointer_batch([p])[0] for p in prompts]
    for b_res, s_res in zip(batched, singles, strict=True):
        assert np.allclose(b_res.logp_vocab, s_res.logp_vocab, atol=1e-5)


def test_systemone_http_pointer_passes_jevbench_check_and_examples() -> None:
    jb = pytest.importorskip("jevbench")
    backend = _make_tiny_pointer_backend(batch_size=8)
    svc = DecisionService(backend=backend, temperature_cal=1.0)
    handler = SystemOneHandler(svc, default_model_name="piedecision-0.8b-v2-pointer")

    server, thread, base_url = start_stdlib_systemone_server(handler, host="127.0.0.1", port=0)
    try:
        models_resp = httpx.get(f"{base_url}/v1/models", timeout=5.0)
        assert models_resp.status_code == 200
        model_info = models_resp.json()["models"][0]
        assert model_info["id"] == "piedecision-0.8b-v2-pointer"
        assert model_info["prompt_version"] == "p2-v1"

        model = jb.systemone(f"{base_url}/v1/systemone", model="piedecision-0.8b-v2-pointer")
        chk = jb.check(model)
        assert chk["model"].startswith("systemone:piedecision-0.8b-v2-pointer@")
        assert set(chk["questions"].keys()) == {"noul", "choice", "score"}

        report = jb.evaluate(model, suite="examples", cache=None, bootstrap=0, progress=False)
        assert report.dimensions["BAT"] == pytest.approx(1.0)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_systemone_pointer_allows_k_gt_26_while_a1_stays_capped() -> None:
    assert MAX_POINTER_SYSTEMONE_OPTIONS == 4096

    ptr_svc = DecisionService(backend=_make_tiny_pointer_backend(), temperature_cal=1.0)
    a1_svc = DecisionService(backend=_DummyA1Backend(), temperature_cal=1.0)

    ptr_handler = SystemOneHandler(ptr_svc, default_model_name="p2-model")
    a1_handler = SystemOneHandler(a1_svc, default_model_name="a1-model")

    payload_k32 = {
        "model": "p2-model",
        "state": {"note": "Pick one of 32 options"},
        "questions": {
            "big_choice": {
                "type": "choice",
                "instructions": "Choose one item",
                "criteria": {f"opt_{i}": f"Option description {i}" for i in range(32)},
            }
        },
    }
    resp = ptr_handler.handle(payload_k32)
    probs = resp["answers"]["big_choice"]["probabilities"]
    assert len(probs) == 32
    assert math.isclose(sum(probs.values()), 1.0, abs_tol=1e-5)

    payload_k27 = {
        "model": "a1-model",
        "state": {"note": "Too many options for a1-v1"},
        "questions": {
            "big_choice": {
                "type": "choice",
                "instructions": "Choose one item",
                "criteria": {f"opt_{i}": f"Option description {i}" for i in range(27)},
            }
        },
    }
    with pytest.raises(SystemOneError) as exc_a1:
        a1_handler.handle(payload_k27)
    assert exc_a1.value.status_code == 422

    # Multi-model handler with a pointer service: unknown model with K=27 returns 404 (not 422)
    multi_handler = SystemOneHandler({"p2-model": ptr_svc, "a1-model": a1_svc})
    with pytest.raises(SystemOneError) as exc_unknown:
        multi_handler.handle({**payload_k27, "model": "does-not-exist"})
    assert exc_unknown.value.status_code == 404
    assert exc_unknown.value.error_code == "MODEL_NOT_FOUND"


def test_systemone_pointer_rejects_prompt_too_long_with_422() -> None:
    backend = _make_tiny_pointer_backend(max_prompt_tokens=32, truncate_state=False)
    svc = DecisionService(backend=backend, temperature_cal=1.0)
    handler = SystemOneHandler(svc, default_model_name="p2-short")

    long_state = {"text": " ".join(f"word{i}" for i in range(100))}
    payload = {
        "model": "p2-short",
        "state": long_state,
        "questions": {"q1": {"type": "noul", "instructions": "Is this long?", "criteria": None}},
    }
    with pytest.raises(SystemOneError) as exc_info:
        handler.handle(payload)
    assert exc_info.value.status_code == 422
    assert exc_info.value.error_code == ErrorCode.PROMPT_TOO_LONG.value


def test_decision_service_decide_with_pointer_backend_and_cli_parse() -> None:
    backend = _make_tiny_pointer_backend()
    svc = DecisionService(
        backend=backend,
        temperature_cal=1.0,
        choice_multi_perm_threshold=0.99,
    )
    req = DecisionRequest(
        state={"msg": "Order #123 delayed"},
        questions={
            "is_delayed": NoulQuestion(type="noul", instructions="Is order delayed?"),
            "team": ChoiceQuestion(
                type="choice",
                instructions="Which team?",
                options=[
                    ChoiceOption(id="shipping", description="Shipping"),
                    ChoiceOption(id="billing", description="Billing"),
                    ChoiceOption(id="returns", description="Returns"),
                ],
            ),
            "severity": ScoreQuestion(
                type="score",
                instructions="Severity level?",
                levels=[
                    ScoreLevel(value=0, description="Low"),
                    ScoreLevel(value=1, description="Medium"),
                    ScoreLevel(value=2, description="High"),
                ],
            ),
        },
    )
    resp, meta = svc.decide(req)
    assert set(resp.answers.keys()) == {"is_delayed", "team", "severity"}
    assert "team" in meta["multi_perm_rescored"]
    assert all(v == pytest.approx(1.0) for v in meta["valid_mass_by_question"].values())

    from scripts.serve_systemone import parse_args

    args = parse_args(
        [
            "--model",
            "checkpoints/p2",
            "--backend",
            "pointer",
            "--max-prompt-tokens",
            "16384",
            "--compile",
        ]
    )
    assert args.backend == "pointer"
    assert args.max_prompt_tokens == 16384
    assert args.max_batch_tokens == 16384
    assert args.compile is True


def test_serve_systemone_max_batch_tokens_defaults() -> None:
    from scripts.serve_systemone import parse_args

    args_ptr = parse_args(["--model", "checkpoints/p2", "--backend", "pointer"])
    assert args_ptr.max_batch_tokens == 16384

    args_vllm = parse_args(["--model", "Qwen/Qwen3.5-0.8B", "--backend", "vllm"])
    assert args_vllm.max_batch_tokens == 8192

    args_tf = parse_args(["--model", "Qwen/Qwen3.5-0.8B", "--backend", "transformers"])
    assert args_tf.max_batch_tokens == 8192

    args_override = parse_args(
        ["--model", "checkpoints/p2", "--backend", "pointer", "--max-batch-tokens", "4096"]
    )
    assert args_override.max_batch_tokens == 4096


def test_pointer_scoring_backend_from_pretrained_cuda_placement_and_dtype_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from transformers import AutoTokenizer

    def _run_case(*, cuda_available: bool, bf16_supported: bool) -> dict[str, Any]:
        backend_stub = _make_tiny_pointer_backend()
        model = backend_stub.model
        backbone_to_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        head_to_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        from_pretrained_calls: list[dict[str, Any]] = []

        def _spy_backbone_to(*args: Any, **kwargs: Any) -> Any:
            backbone_to_calls.append((args, kwargs))
            return model.backbone

        def _spy_head_to(*args: Any, **kwargs: Any) -> Any:
            head_to_calls.append((args, kwargs))
            return model.head

        def _fake_from_pretrained(
            model_dir: Any,
            *,
            dtype: Any = None,
            device_map: Any = None,
        ) -> PieDecisionPointerModel:
            from_pretrained_calls.append(
                {"model_dir": str(model_dir), "dtype": dtype, "device_map": device_map}
            )
            return model

        monkeypatch.setattr(model.backbone, "to", _spy_backbone_to)
        monkeypatch.setattr(model.head, "to", _spy_head_to)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: bf16_supported)
        monkeypatch.setattr(PieDecisionPointerModel, "from_pretrained", _fake_from_pretrained)
        monkeypatch.setattr(
            AutoTokenizer,
            "from_pretrained",
            classmethod(lambda cls, path: _BoundedStubTokenizer()),
        )

        PointerScoringBackend.from_pretrained("dummy/pointer_ckpt")
        return {
            "from_pretrained": from_pretrained_calls,
            "backbone_to": backbone_to_calls,
            "head_to": head_to_calls,
        }

    # CUDA + BF16 supported -> bfloat16 default + backbone.to("cuda") + head.to(device="cuda", dtype=float32)
    bf16_res = _run_case(cuda_available=True, bf16_supported=True)
    assert bf16_res["from_pretrained"] == [
        {"model_dir": "dummy/pointer_ckpt", "dtype": torch.bfloat16, "device_map": None}
    ]
    assert bf16_res["backbone_to"] == [(("cuda",), {})]
    assert bf16_res["head_to"] == [((), {"device": "cuda", "dtype": torch.float32})]

    # CUDA without BF16 -> float16 default + same CUDA placement
    fp16_res = _run_case(cuda_available=True, bf16_supported=False)
    assert fp16_res["from_pretrained"] == [
        {"model_dir": "dummy/pointer_ckpt", "dtype": torch.float16, "device_map": None}
    ]
    assert fp16_res["backbone_to"] == [(("cuda",), {})]
    assert fp16_res["head_to"] == [((), {"device": "cuda", "dtype": torch.float32})]

    # CPU only -> dtype=None unchanged, no .to("cuda") calls
    cpu_res = _run_case(cuda_available=False, bf16_supported=False)
    assert cpu_res["from_pretrained"] == [
        {"model_dir": "dummy/pointer_ckpt", "dtype": None, "device_map": None}
    ]
    assert cpu_res["backbone_to"] == []
    assert cpu_res["head_to"] == []


def test_systemone_and_decision_service_support_p2_v2_hybrid_pointer() -> None:
    torch.manual_seed(77)
    vocab_size = 256
    cfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    backbone = Qwen2Model(cfg)
    p_cfg = PieDecisionPointerConfig(
        base_model="tiny-qwen2-v22",
        prompt_version="p2-v2",
        hidden_size=32,
        proj_dim=16,
        residual_dim=16,
        train_mode="full",
        use_lm_anchor=True,
        cross_option_layers=1,
        cross_option_heads=4,
        cross_option_gate_init=0.1,
    )
    model = PieDecisionPointerModel(backbone=backbone, config=p_cfg)
    assert model.head.letter_lm_weight is not None
    model.head.set_letter_lm_weight(torch.randn(26, 32))
    model.eval()

    backend = PointerScoringBackend(model=model, tokenizer=_BoundedStubTokenizer(vocab_size=vocab_size))
    assert backend.prompt_format == "p2-v2"

    svc = DecisionService(backend=backend, temperature_cal=1.0)
    handler = SystemOneHandler(svc, default_model_name="piedecision-v2-2")
    assert handler.list_models()[0]["prompt_version"] == "p2-v2"

    resp = handler.handle(
        {
            "model": "piedecision-v2-2",
            "state": {"ticket": "duplicate charge"},
            "questions": {
                "q_noul": {"type": "noul", "instructions": "Is it duplicate?", "criteria": None},
                "q_big": {
                    "type": "choice",
                    "instructions": "Pick one of 30",
                    "criteria": {f"opt_{i}": f"Option {i}" for i in range(30)},
                },
            },
        }
    )
    assert 0.0 <= resp["answers"]["q_noul"]["noul"] <= 1.0
    assert len(resp["answers"]["q_big"]["probabilities"]) == 30
    assert math.isclose(sum(resp["answers"]["q_big"]["probabilities"].values()), 1.0, abs_tol=1e-5)

    req = DecisionRequest(
        state={"msg": "Delay"},
        questions={"is_delayed": NoulQuestion(type="noul", instructions="Delayed?")},
    )
    d_resp, _meta = svc.decide(req)
    assert "is_delayed" in d_resp.answers


def test_pointer_scoring_backend_tpu_static_buckets_exact_parity_and_oom_split() -> None:
    backend_dyn = _make_tiny_pointer_backend(batch_size=4, seed=77)
    backend_tpu = PointerScoringBackend(
        model=backend_dyn.model,
        tokenizer=backend_dyn.tokenizer,
        max_prompt_tokens=16384,
        batch_size=4,
        max_batch_tokens=16384,
        static_shape_buckets=True,
        seq_buckets=(128, 256, 512),
        k_buckets=(8, 16),
    )

    state = {"ticket": "Verify TPU static bucketing parity"}
    prompts = [
        render_pointer_prompt(state, NoulQuestion(type="noul", instructions="Urgent?"), sample_id="t1"),
        render_pointer_prompt(
            state,
            ChoiceQuestion(
                type="choice",
                instructions="Route",
                options=[
                    ChoiceOption(id="a", description="Alpha"),
                    ChoiceOption(id="b", description="Beta"),
                    ChoiceOption(id="c", description="Gamma"),
                ],
            ),
            sample_id="t2",
        ),
        render_pointer_prompt(
            state,
            ScoreQuestion(
                type="score",
                instructions="Severity",
                levels=[ScoreLevel(value=i, description=f"L{i}") for i in range(4)],
            ),
            sample_id="t3",
        ),
    ]

    seen_shapes: list[tuple[int, int, int]] = []
    orig_model = backend_tpu.model

    class _SpyModel:
        def __getattr__(self, name: str) -> Any:
            return getattr(orig_model, name)

        def __call__(self, **kwargs: Any) -> torch.Tensor:
            seen_shapes.append(
                (
                    int(kwargs["input_ids"].shape[0]),
                    int(kwargs["input_ids"].shape[1]),
                    int(kwargs["option_mask"].shape[1]),
                )
            )
            return orig_model(**kwargs)

    backend_tpu.model = _SpyModel()
    res_dyn = backend_dyn.score_pointer_batch(prompts)
    res_tpu = backend_tpu.score_pointer_batch(prompts)

    assert seen_shapes == [(4, 128, 8)]
    assert len(res_tpu) == 3
    for d_r, t_r in zip(res_dyn, res_tpu, strict=True):
        assert np.allclose(d_r.logp_vocab, t_r.logp_vocab, atol=1e-5)

    # TPU RESOURCE_EXHAUSTED HBM OOM triggers recursive sub-batch split
    oom_calls: list[int] = []

    class _OomOnceModel:
        def __getattr__(self, name: str) -> Any:
            return getattr(orig_model, name)

        def __call__(self, **kwargs: Any) -> torch.Tensor:
            real_n = int(kwargs["option_mask"].any(dim=-1).sum().item())
            oom_calls.append(real_n)
            if real_n > 2:
                raise RuntimeError("RESOURCE_EXHAUSTED: TPU HBM out of memory")
            return orig_model(**kwargs)

    backend_tpu.model = _OomOnceModel()
    res_oom = backend_tpu.score_pointer_batch(prompts)
    assert oom_calls == [3, 1, 2]
    for d_r, o_r in zip(res_dyn, res_oom, strict=True):
        assert np.allclose(d_r.logp_vocab, o_r.logp_vocab, atol=1e-5)


def test_dynamic_batching_coalesces_concurrent_requests_with_exact_parity() -> None:
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    ref_backend = _make_tiny_pointer_backend(batch_size=8, seed=88)
    dyn_backend = PointerScoringBackend(
        model=ref_backend.model,
        tokenizer=ref_backend.tokenizer,
        max_prompt_tokens=16384,
        batch_size=8,
        max_batch_tokens=16384,
        dynamic_batching=True,
        dynamic_batch_wait_ms=0.0,
        max_queue_size=32,
    )
    try:
        req_prompts = [
            [
                render_pointer_prompt(
                    {"case": f"req_{i}", "note": "short state"},
                    ChoiceQuestion(
                        type="choice",
                        instructions=f"Pick option for req {i}",
                        options=[
                            ChoiceOption(id="a", description=f"Opt A {i}"),
                            ChoiceOption(id="b", description=f"Opt B {i}"),
                            ChoiceOption(id="c", description=f"Opt C {i}"),
                        ],
                    ),
                    sample_id=f"r{i}",
                )
            ]
            for i in range(5)
        ]
        # Add a 2-question multi-prompt request to test exact demux ordering
        req_prompts[4].append(
            render_pointer_prompt(
                {"case": "req_4", "note": "short state"},
                NoulQuestion(type="noul", instructions="Is req 4 urgent?"),
                sample_id="r4_q2",
            )
        )
        expected = [ref_backend.score_pointer_batch(ps) for ps in req_prompts]

        seen_batch_sizes: list[int] = []
        first_call_entered = threading.Event()
        release_first_call = threading.Event()
        orig_model = dyn_backend.model

        class _GatedSpyModel:
            def __getattr__(self, name: str) -> Any:
                return getattr(orig_model, name)

            def __call__(self, **kwargs: Any) -> torch.Tensor:
                bsz = int(kwargs["input_ids"].shape[0])
                seen_batch_sizes.append(bsz)
                if len(seen_batch_sizes) == 1:
                    first_call_entered.set()
                    release_first_call.wait(timeout=2.0)
                return orig_model(**kwargs)

        dyn_backend.model = _GatedSpyModel()

        timings_by_req: dict[int, dict[str, float]] = {}

        def _call(idx: int) -> list[ScoringResult]:
            res = dyn_backend.score_pointer_batch(req_prompts[idx])
            timings_by_req[idx] = dyn_backend.get_last_stage_timings_ms()
            return res

        with ThreadPoolExecutor(max_workers=5) as pool:
            f0 = pool.submit(_call, 0)
            assert first_call_entered.wait(timeout=2.0)
            # Submit 4 concurrent requests while GPU worker is busy on req 0
            rest_futs = [pool.submit(_call, i) for i in range(1, 5)]
            time.sleep(0.03)
            release_first_call.set()
            actual = [f0.result()] + [f.result() for f in rest_futs]

        # Concurrent requests must have coalesced into a shared GPU forward pass (bsz >= 2)
        assert seen_batch_sizes[0] == 1
        assert max(seen_batch_sizes[1:]) >= 2, f"Expected coalesced batch, got {seen_batch_sizes}"

        # Exact mathematical parity with serial batch=1 and exact multi-question demuxing
        for idx, (exp_list, act_list) in enumerate(zip(expected, actual, strict=True)):
            assert len(act_list) == len(exp_list)
            for e_r, a_r in zip(exp_list, act_list, strict=True):
                assert np.allclose(a_r.logp_vocab, e_r.logp_vocab, atol=1e-5), f"Mismatch at req {idx}"
            t_info = timings_by_req[idx]
            assert set(t_info.keys()) >= {"encode_ms", "lock_wait_ms", "collate_ms", "forward_ms"}
            assert t_info["coalesced_batch_size"] >= 1
    finally:
        dyn_backend.close()


def test_dynamic_batching_short_priority_anti_starvation_backpressure_and_cli() -> None:
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from scripts.serve_systemone import parse_args

    cli_args = parse_args(
        [
            "--model",
            "letoan9319/PieDecision-2-2B",
            "--backend",
            "pointer",
            "--dynamic-batching",
            "--dynamic-batch-wait-ms",
            "1.5",
            "--max-queue-size",
            "64",
            "--long-prompt-max-wait-ms",
            "40.0",
        ]
    )
    assert cli_args.dynamic_batching is True
    assert cli_args.dynamic_batch_wait_ms == pytest.approx(1.5)
    assert cli_args.max_queue_size == 64
    assert cli_args.long_prompt_max_wait_ms == pytest.approx(40.0)

    # Test bounded queue backpressure + short-first ordering with anti-starvation cap
    ref_backend = _make_tiny_pointer_backend(batch_size=1, seed=91)
    dyn_backend = PointerScoringBackend(
        model=ref_backend.model,
        tokenizer=ref_backend.tokenizer,
        max_prompt_tokens=16384,
        batch_size=1,
        max_batch_tokens=16384,
        dynamic_batching=True,
        dynamic_batch_wait_ms=0.0,
        max_queue_size=2,
        long_prompt_max_wait_ms=1000.0,
    )
    try:
        entered = threading.Event()
        release = threading.Event()
        seen_seq_lens: list[int] = []
        orig_model = dyn_backend.model

        class _BlockFirstModel:
            def __getattr__(self, name: str) -> Any:
                return getattr(orig_model, name)

            def __call__(self, **kwargs: Any) -> torch.Tensor:
                seen_seq_lens.append(int(kwargs["input_ids"].shape[1]))
                if len(seen_seq_lens) == 1:
                    entered.set()
                    release.wait(timeout=2.0)
                return orig_model(**kwargs)

        dyn_backend.model = _BlockFirstModel()

        p_block = [render_pointer_prompt({"k": "blocker"}, NoulQuestion(type="noul", instructions="Hold?"))]
        p_long = [
            render_pointer_prompt(
                {"body": " ".join(f"tok_{i}" for i in range(60))},
                NoulQuestion(type="noul", instructions="Long prompt?"),
            )
        ]
        p_short = [render_pointer_prompt({"k": "tiny"}, NoulQuestion(type="noul", instructions="Short?"))]

        with ThreadPoolExecutor(max_workers=4) as pool:
            f_hold = pool.submit(dyn_backend.score_pointer_batch, p_block)
            assert entered.wait(timeout=2.0)
            # Fill bounded queue of size 2: long prompt queued FIRST, short prompt queued SECOND
            f_long = pool.submit(dyn_backend.score_pointer_batch, p_long)
            time.sleep(0.02)
            f_short = pool.submit(dyn_backend.score_pointer_batch, p_short)
            time.sleep(0.02)

            # 3rd queued item exceeds max_queue_size=2 -> immediate structured rejection
            from piedecision.schema import PieDecisionError

            with pytest.raises(PieDecisionError, match="queue"):
                dyn_backend.score_pointer_batch(p_short)

            release.set()
            assert len(f_hold.result()) == 1
            assert len(f_long.result()) == 1
            assert len(f_short.result()) == 1

        # With batch_size=1 and short-first scheduling, short prompt must execute BEFORE long prompt
        assert len(seen_seq_lens) == 3
        assert seen_seq_lens[1] < seen_seq_lens[2], f"Expected short-first order, got {seen_seq_lens}"
    finally:
        dyn_backend.close()


def test_pointer_static_buckets_cuda_parity_and_compile_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts.serve_systemone import parse_args

    cli = parse_args(
        [
            "--model",
            "letoan9319/PieDecision-2-2B",
            "--backend",
            "pointer",
            "--compile",
            "--compile-mode",
            "reduce-overhead",
            "--static-shape-buckets",
        ]
    )
    assert cli.compile is True
    assert cli.compile_mode == "reduce-overhead"
    assert cli.tpu_static_shapes is True

    # Parity check (Mục 07 stop condition: 100% argmax match, max prob diff <= 0.001)
    eager_backend = _make_tiny_pointer_backend(batch_size=8, seed=107)
    static_backend = PointerScoringBackend(
        model=eager_backend.model,
        tokenizer=eager_backend.tokenizer,
        max_prompt_tokens=16384,
        batch_size=8,
        max_batch_tokens=16384,
        static_shape_buckets=True,
        seq_buckets=(64, 128, 256),
        k_buckets=(4, 8),
    )

    seen_shapes: list[tuple[int, int, int]] = []
    orig_model = static_backend.model

    class _ShapeSpy:
        def __getattr__(self, name: str) -> Any:
            return getattr(orig_model, name)

        def __call__(self, **kwargs: Any) -> torch.Tensor:
            seen_shapes.append(
                (
                    int(kwargs["input_ids"].shape[0]),
                    int(kwargs["input_ids"].shape[1]),
                    int(kwargs["option_mask"].shape[1]),
                )
            )
            return orig_model(**kwargs)

    static_backend.model = _ShapeSpy()

    state = {"order": "ORD-99", "days": 6, "sealed": True}
    prompts = [
        render_pointer_prompt(state, NoulQuestion(type="noul", instructions="Eligible?"), sample_id="s1"),
        render_pointer_prompt(
            state,
            ChoiceQuestion(
                type="choice",
                instructions="Choose route",
                options=[
                    ChoiceOption(id="a", description="Approve"),
                    ChoiceOption(id="b", description="Reject"),
                    ChoiceOption(id="c", description="Escalate"),
                ],
            ),
            sample_id="s2",
        ),
        render_pointer_prompt(
            state,
            ScoreQuestion(
                type="score",
                instructions="Priority",
                levels=[
                    ScoreLevel(value=0, description="Low"),
                    ScoreLevel(value=1, description="Mid"),
                    ScoreLevel(value=2, description="High"),
                ],
            ),
            sample_id="s3",
        ),
    ]

    # Single-item batch MUST stay B=1 (not padded to batch_size=8!)
    single_eager = eager_backend.score_pointer_batch([prompts[1]])[0]
    single_static = static_backend.score_pointer_batch([prompts[1]])[0]
    assert seen_shapes[-1][0] == 1
    assert seen_shapes[-1][1] in (64, 128, 256)
    assert seen_shapes[-1][2] == 4
    p_e = np.exp(single_eager.logp_vocab.astype(np.float64))
    p_s = np.exp(single_static.logp_vocab.astype(np.float64))
    assert int(np.argmax(p_e)) == int(np.argmax(p_s))
    assert float(np.max(np.abs(p_e - p_s))) <= 1e-4

    # 3-item batch snaps to B=4 on non-TPU ladder and matches eager within 1e-4
    batch_eager = eager_backend.score_pointer_batch(prompts)
    batch_static = static_backend.score_pointer_batch(prompts)
    assert seen_shapes[-1][0] == 4
    for er, sr in zip(batch_eager, batch_static, strict=True):
        pe = np.exp(er.logp_vocab.astype(np.float64))
        ps = np.exp(sr.logp_vocab.astype(np.float64))
        assert int(np.argmax(pe)) == int(np.argmax(ps))
        assert float(np.max(np.abs(pe - ps))) <= 1e-4

    # Graceful runtime fallback when compiled model raises on first forward (zero dropped requests!)
    def _failing_compiled(**kwargs: Any) -> torch.Tensor:
        raise RuntimeError("Simulated CUDAGraph capture failure in custom Triton kernel")

    fallback_backend = PointerScoringBackend(
        model=eager_backend.model,
        tokenizer=eager_backend.tokenizer,
        max_prompt_tokens=16384,
        batch_size=8,
        max_batch_tokens=16384,
        compile_model=False,
    )
    fallback_backend.compile_model = True
    fallback_backend.model = _failing_compiled
    with pytest.warns(RuntimeWarning, match="falling back to eager"):
        fb_res = fallback_backend.score_pointer_batch([prompts[1]])[0]
    assert fallback_backend.compile_model is False
    assert fallback_backend.model is fallback_backend._eager_model
    assert np.allclose(fb_res.logp_vocab, single_eager.logp_vocab, atol=1e-5)



