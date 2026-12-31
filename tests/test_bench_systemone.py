"""Tests for scripts/bench_systemone.py (serial + open-loop HTTP latency benchmark) & server timing telemetry."""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from piedecision.prompts import RenderedPrompt
from piedecision.serve import DecisionService, ScoringResult
from piedecision.systemone import (
    SystemOneHandler,
    start_stdlib_systemone_server,
)


class _SleepyDeterministicBackend:
    """Deterministic stub backend with optional artificial delay and failure injection."""

    def __init__(self, *, sleep_s: float = 0.0, fail_every: int = 0) -> None:
        self.sleep_s = float(sleep_s)
        self.fail_every = int(fail_every)
        self._calls = 0

    def score_batch(self, prompts: list[RenderedPrompt]) -> list[ScoringResult]:
        self._calls += 1
        if self.sleep_s > 0.0:
            time.sleep(self.sleep_s)
        if self.fail_every > 0 and self._calls % self.fail_every == 0:
            raise RuntimeError("injected backend error")
        out: list[ScoringResult] = []
        for rp in prompts:
            k = len(rp.canonical_option_ids)
            logits = np.zeros(k, dtype=np.float64)
            logits[0] = 1.0
            lse = float(np.logaddexp.reduce(logits))
            out.append(ScoringResult(logp_vocab=(logits - lse).astype(np.float32), valid_mass=1.0))
        return out


class _ExactWordTokenizer:
    """Deterministic offline tokenizer producing 1 token per whitespace-delimited word."""

    def __init__(self) -> None:
        self.pad_token_id = 0
        self.eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        ids: list[int] = []
        for tok in text.split():
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest()
            ids.append(2 + (int.from_bytes(digest, "little") % 200))
        return ids

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs: Any,
    ) -> str:
        del kwargs
        assert tokenize is False and add_generation_prompt is True
        return f"<|im_start|>user\n {messages[0]['content']} <|im_end|>\n<|im_start|>assistant\n"


def test_bench_serial_separates_first_post_warmup_and_validates_timings_header(
    tmp_path: Path,
) -> None:
    from scripts.bench_systemone import (
        build_builtin_cases,
        discover_model_id,
        main,
        run_serial_benchmark,
    )

    backend = _SleepyDeterministicBackend(sleep_s=0.002)
    svc = DecisionService(backend=backend, temperature_cal=1.0)
    handler = SystemOneHandler(svc, default_model_name="piedecision-2.1.1-2b")
    server, thread, base_url = start_stdlib_systemone_server(handler, host="127.0.0.1", port=0)
    try:
        assert discover_model_id(base_url) == "piedecision-2.1.1-2b"
        cases = build_builtin_cases(questions_per_request=1, count=10)
        report = run_serial_benchmark(
            base_url,
            cases,
            model="piedecision-2.1.1-2b",
            warmup=3,
            runs=12,
        )
        assert report["model"] == "piedecision-2.1.1-2b"
        assert report["mode"] == "serial"
        assert report["first_post_ms"] > 0.0
        assert report["warmup"]["count"] == 3
        assert report["all_attempts"]["count"] == 12
        assert report["successful"]["count"] == 12
        assert report["errors"] == 0
        assert report["error_rate"] == 0.0
        assert report["new_connections_measured"] == 0
        assert report["valid_warm_run"] is True
        assert report["unique_inputs"] == 10
        assert len(report["input_sha256"]) == 64
        # Server timing breakdown header must be captured cleanly without leaking payloads
        assert "server_timings_ms" in report
        assert report["server_timings_ms"]["handler_total_ms"]["count"] == 12
        serialized = json.dumps(report)
        assert "state" not in report
        assert "answers" not in report
        assert "Đủ điều kiện" not in serialized

        # CLI must write JSON and strictly refuse overwriting an existing output file
        out_file = tmp_path / "serial_out.json"
        main(
            [
                "--url",
                base_url,
                "--questions",
                "5",
                "--warmup",
                "2",
                "--runs",
                "5",
                "--out",
                str(out_file),
            ]
        )
        saved = json.loads(out_file.read_text(encoding="utf-8"))
        assert saved["questions_per_request"] == 5
        assert saved["all_attempts"]["count"] == 5
        assert saved["decisions_per_sec"] > 0.0

        with pytest.raises(FileExistsError):
            main(
                [
                    "--url",
                    base_url,
                    "--questions",
                    "1",
                    "--warmup",
                    "1",
                    "--runs",
                    "2",
                    "--out",
                    str(out_file),
                ]
            )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_bench_serial_includes_errors_in_all_attempts_and_marks_invalid_warm_run() -> None:
    from scripts.bench_systemone import build_builtin_cases, run_serial_benchmark

    backend = _SleepyDeterministicBackend(sleep_s=0.001, fail_every=4)
    svc = DecisionService(backend=backend, temperature_cal=1.0)
    handler = SystemOneHandler(svc, default_model_name="piedecision-2-2b")
    server, thread, base_url = start_stdlib_systemone_server(handler, host="127.0.0.1", port=0)
    try:
        cases = build_builtin_cases(questions_per_request=1, count=6)
        report = run_serial_benchmark(
            base_url,
            cases,
            model="piedecision-2-2b",
            warmup=1,
            runs=8,
        )
        assert report["all_attempts"]["count"] == 8
        assert report["errors"] >= 1
        assert report["successful"]["count"] + report["errors"] == 8
        assert report["error_rate"] == pytest.approx(report["errors"] / 8.0)
        assert report["valid_warm_run"] is False
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_bench_standard_case_validation_enforces_token_window_and_lang_balance() -> None:
    from scripts.bench_systemone import validate_standard_cases

    tok = _ExactWordTokenizer()

    def _make_case(lang: str, pad_words: int) -> dict[str, Any]:
        return {
            "lang": lang,
            "state": {"notes": " ".join(f"w{i}" for i in range(pad_words))},
            "questions": {
                "q1": {
                    "type": "choice",
                    "instructions": "Select the best status based on the rule.",
                    "criteria": {
                        "a": "Eligible option one",
                        "b": "Expired option two",
                        "c": "Excluded option three",
                        "d": "Missing info four",
                    },
                }
            },
        }

    # Find exact pad_words that lands strictly inside [224, 256]
    from piedecision.pointer_prompts import encode_pointer_prompt, render_systemone_pointer_prompt

    probe = _make_case("vi", 180)
    pp = render_systemone_pointer_prompt(probe["state"], probe["questions"]["q1"])
    base_len = len(encode_pointer_prompt(pp, tok).input_ids)
    target_pad = 180 + (240 - base_len)

    good_cases = [_make_case("vi", target_pad), _make_case("en", target_pad)]
    stats = validate_standard_cases(good_cases, tok, min_tokens=224, max_tokens=256)
    assert stats["count"] == 2
    assert stats["lang_counts"] == {"vi": 1, "en": 1}
    assert 224 <= stats["min_tokens"] <= stats["max_tokens"] <= 256

    # Reject out-of-range length
    too_short = [_make_case("vi", 5), _make_case("en", 5)]
    with pytest.raises(ValueError, match="224"):
        validate_standard_cases(too_short, tok, min_tokens=224, max_tokens=256)

    # Reject imbalanced language split
    imbalanced = [_make_case("vi", target_pad), _make_case("vi", target_pad)]
    with pytest.raises(ValueError, match="language"):
        validate_standard_cases(imbalanced, tok, min_tokens=224, max_tokens=256)


def test_bench_open_loop_dispatches_on_schedule_and_logs_per_request_telemetry(
    tmp_path: Path,
) -> None:
    from scripts.bench_systemone import build_builtin_cases, run_open_loop_benchmark

    backend = _SleepyDeterministicBackend(sleep_s=0.015)
    svc = DecisionService(backend=backend, temperature_cal=1.0)
    handler = SystemOneHandler(svc, default_model_name="piedecision-2.1.1-2b")
    server, thread, base_url = start_stdlib_systemone_server(handler, host="127.0.0.1", port=0)
    try:
        cases = build_builtin_cases(questions_per_request=1, count=8)
        log_path = tmp_path / "open_loop.jsonl"
        report = run_open_loop_benchmark(
            base_url,
            cases,
            model="piedecision-2.1.1-2b",
            rate_rps=40.0,
            runs=12,
            warmup=2,
            timeout_s=5.0,
            max_inflight=16,
            log_jsonl=log_path,
        )
        assert report["mode"] == "open-loop"
        assert report["scheduled"] == 12
        assert report["sent"] == 12
        assert report["completed"] == 12
        assert report["succeeded"] == 12
        assert report["errors"] == 0
        assert report["timeouts"] == 0
        assert report["max_inflight"] >= 1
        assert report["all_attempts"]["e2e_ms"]["count"] == 12
        assert report["all_attempts"]["service_ms"]["count"] == 12
        assert report["successful"]["e2e_ms"]["p95_ms"] >= report["successful"]["e2e_ms"]["p50_ms"]
        assert math.isfinite(report["decisions_per_sec"]) and report["decisions_per_sec"] > 0.0

        rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]
        assert len(rows) == 12
        for row in rows:
            assert set(row.keys()) >= {
                "req_id",
                "scheduled_s",
                "sent_s",
                "done_s",
                "queue_delay_ms",
                "service_ms",
                "e2e_ms",
                "inflight_at_send",
                "status",
                "ok",
            }
            assert "state" not in row and "answers" not in row
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_fastapi_systemone_emits_stage_timings_header_without_altering_body() -> None:
    fastapi_testclient = pytest.importorskip("fastapi.testclient")
    from piedecision.serve import create_fastapi_app

    svc = DecisionService(backend=_SleepyDeterministicBackend(sleep_s=0.001), temperature_cal=1.0)
    app = create_fastapi_app(svc, model_name="piedecision-2.1.1-2b")
    client = fastapi_testclient.TestClient(app)
    resp = client.post(
        "/v1/systemone",
        json={
            "model": "piedecision-2.1.1-2b",
            "state": {"ok": True},
            "questions": {"q1": {"type": "noul", "instructions": "Is ok?"}},
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert set(body.keys()) == {"model", "answers"}
    header = resp.headers.get("X-PieDecision-Timings-Ms")
    assert header is not None
    timings = json.loads(header)
    assert set(timings.keys()) >= {"render_ms", "backend_ms", "postprocess_ms", "handler_total_ms"}

