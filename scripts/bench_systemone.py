"""Standardized HTTP/1.1 serial & open-loop latency benchmark for `POST /v1/systemone`.

Supports:
1. Warm HTTP/1.1 keep-alive serial latency (`--mode serial`, default):
   - Separates `first_post_ms` (fresh TCP connection) and `warmup` from measured runs.
   - Records nearest-rank p50 / p95 / p99 for both `all_attempts` (including errors/timeouts)
     and `successful`, plus `new_connections_measured`, `valid_warm_run`, `input_sha256`,
     and optional server-side per-stage timings (`X-PieDecision-Timings-Ms`).
2. Standard single-question validation (`--standard` + `--tokenizer-dir`):
   - Enforces balanced VI/EN cases, 1 four-option `choice` question per case, and exact
     `p2-v1` encoded prompt length in `[224, 256]` tokens.
3. Open-loop arrival-rate load testing (`--mode open-loop --rate <req/s>`):
   - Dispatches independent requests strictly on schedule regardless of server slowness
     (no coordinated omission), tracking scheduled/sent/done timestamps, queue delay,
     service time, e2e latency, inflight concurrency, timeouts, errors, and optional
     anonymized JSONL request logs (`--log-jsonl`).

Never writes raw `state`, `questions`, or `answers` into reports, and refuses to overwrite
existing output files.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import random
import threading
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from piedecision.pointer_prompts import (
    POINTER_PROMPT_VERSION,
    encode_pointer_prompt,
    render_systemone_pointer_prompt,
)

PROB_SUM_TOL = 1e-4


def nearest_rank_percentile(values: Sequence[float], q: float) -> float:
    """Compute exact nearest-rank percentile for q in (0, 1]."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    idx = min(len(ordered) - 1, max(0, math.ceil(float(q) * len(ordered)) - 1))
    return ordered[idx]


def summarize_latencies(values: Sequence[float]) -> dict[str, Any]:
    """Return nearest-rank p50/p95/p99 and mean/min/max latency stats in ms."""
    n = len(values)
    if n == 0:
        return {
            "count": 0,
            "p50_ms": None,
            "p95_ms": None,
            "p99_ms": None,
            "mean_ms": None,
            "min_ms": None,
            "max_ms": None,
        }
    ordered = sorted(float(v) for v in values)
    return {
        "count": n,
        "p50_ms": round(nearest_rank_percentile(ordered, 0.50), 3),
        "p95_ms": round(nearest_rank_percentile(ordered, 0.95), 3),
        "p99_ms": round(nearest_rank_percentile(ordered, 0.99), 3),
        "mean_ms": round(sum(ordered) / n, 3),
        "min_ms": round(ordered[0], 3),
        "max_ms": round(ordered[-1], 3),
    }


def _aggregate_server_timings(samples: Sequence[Mapping[str, float]]) -> dict[str, Any]:
    """Aggregate per-stage server timings (ms) across requests."""
    buckets: dict[str, list[float]] = {}
    for row in samples:
        for key, val in row.items():
            if isinstance(val, (int, float)) and math.isfinite(float(val)):
                buckets.setdefault(str(key), []).append(float(val))
    return {k: summarize_latencies(vs) for k, vs in sorted(buckets.items())}


def build_builtin_cases(questions_per_request: int = 1, count: int = 40) -> list[dict[str, Any]]:
    """Generate deterministic bilingual VI/EN synthetic cases for connectivity & smoke checks."""
    q_count = int(questions_per_request)
    if q_count < 1:
        raise ValueError(f"questions_per_request must be >= 1, got {q_count}")
    cases: list[dict[str, Any]] = []
    for idx in range(int(count)):
        is_vi = idx % 2 == 0
        days = 5 + (idx % 6)
        sealed = idx % 3 != 0
        custom = idx % 5 == 0
        if is_vi:
            state: dict[str, Any] = {
                "ma_don": f"VN-{1000 + idx}",
                "so_ngay": days,
                "niem_phong": sealed,
                "hang_dat_rieng": custom,
                "kenh": "web",
            }
            q_templates: list[tuple[str, dict[str, Any]]] = [
                (
                    "q1",
                    {
                        "type": "choice",
                        "instructions": "Đổi trong 7 ngày nếu còn niêm phong, trừ hàng đặt riêng. Chọn trạng thái.",
                        "criteria": {
                            "a": "Đủ điều kiện",
                            "b": "Quá hạn",
                            "c": "Bị loại trừ",
                            "d": "Thiếu dữ kiện",
                        },
                    },
                ),
                (
                    "q2",
                    {
                        "type": "noul",
                        "instructions": "Đơn hàng có còn trong thời hạn 7 ngày hay không?",
                    },
                ),
                (
                    "q3",
                    {
                        "type": "score",
                        "instructions": "Đánh giá mức độ ưu tiên xử lý yêu cầu hỗ trợ.",
                        "criteria": ["Thấp", "Trung bình", "Cao", "Khẩn cấp"],
                    },
                ),
                (
                    "q4",
                    {
                        "type": "noul",
                        "instructions": "Sản phẩm thuộc nhóm hàng đặt riêng cần loại trừ?",
                    },
                ),
                (
                    "q5",
                    {
                        "type": "choice",
                        "instructions": "Chuyển yêu cầu đến bộ phận phù hợp.",
                        "criteria": {
                            "ops": "Vận hành đổi trả",
                            "cs": "Chăm sóc khách hàng",
                            "billing": "Thanh toán",
                            "other": "Bộ phận khác",
                        },
                    },
                ),
            ]
        else:
            state = {
                "order_id": f"EN-{1000 + idx}",
                "days_since_purchase": days,
                "seal_intact": sealed,
                "custom_order": custom,
                "channel": "web",
            }
            q_templates = [
                (
                    "q1",
                    {
                        "type": "choice",
                        "instructions": "Returnable within 7 days if seal intact, excluding custom orders. Select status.",
                        "criteria": {
                            "a": "Eligible",
                            "b": "Expired",
                            "c": "Excluded",
                            "d": "Insufficient evidence",
                        },
                    },
                ),
                (
                    "q2",
                    {
                        "type": "noul",
                        "instructions": "Is the order still within the 7-day return window?",
                    },
                ),
                (
                    "q3",
                    {
                        "type": "score",
                        "instructions": "Rate handling priority for this support ticket.",
                        "criteria": ["Low", "Medium", "High", "Urgent"],
                    },
                ),
                (
                    "q4",
                    {
                        "type": "noul",
                        "instructions": "Does this item belong to the excluded custom-order class?",
                    },
                ),
                (
                    "q5",
                    {
                        "type": "choice",
                        "instructions": "Route this request to the owning team.",
                        "criteria": {
                            "ops": "Returns operations",
                            "cs": "Customer support",
                            "billing": "Billing",
                            "other": "Other team",
                        },
                    },
                ),
            ]

        questions: dict[str, Any] = {}
        for qi in range(q_count):
            _, tpl = q_templates[qi % len(q_templates)]
            questions[f"q{qi + 1}"] = dict(tpl)
        cases.append({"lang": "vi" if is_vi else "en", "state": state, "questions": questions})
    return cases


def compute_cases_sha256(cases: Sequence[Mapping[str, Any]]) -> str:
    """Compute a deterministic SHA-256 over the ordered benchmark cases."""
    h = hashlib.sha256()
    for case in cases:
        line = json.dumps(case, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        h.update(line.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def load_cases_jsonl(path: Path) -> tuple[list[dict[str, Any]], str]:
    """Load UTF-8 JSONL benchmark cases and compute the raw file SHA-256."""
    raw_bytes = path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    cases: list[dict[str, Any]] = []
    for line_no, line in enumerate(raw_bytes.decode("utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)
        if not isinstance(obj, dict) or "state" not in obj or "questions" not in obj:
            raise ValueError(f"Line {line_no} in {path}: expected JSON object with 'state' and 'questions'")
        cases.append(obj)
    if not cases:
        raise ValueError(f"Cases file {path} contains no valid JSONL entries")
    return cases, sha


def validate_standard_cases(
    cases: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    min_tokens: int = 224,
    max_tokens: int = 256,
    prompt_version: str = POINTER_PROMPT_VERSION,
) -> dict[str, Any]:
    """Enforce Section 03 standard single-question 224-256 token 4-option VI/EN criteria."""
    if not cases:
        raise ValueError("Standard mode requires at least 1 case")

    lang_counts = {"vi": 0, "en": 0}
    lengths: list[int] = []
    for idx, case in enumerate(cases):
        lang = str(case.get("lang", "")).strip().lower()
        if lang not in lang_counts:
            raise ValueError(f"Case {idx}: 'lang' must be 'vi' or 'en', got {lang!r}")
        lang_counts[lang] += 1

        questions = case.get("questions")
        if not isinstance(questions, Mapping) or len(questions) != 1:
            raise ValueError(
                f"Case {idx}: standard mode requires exactly 1 question, got {len(questions) if isinstance(questions, Mapping) else type(questions).__name__}"
            )
        q_key, q_obj = next(iter(questions.items()))
        if not isinstance(q_obj, Mapping) or q_obj.get("type") != "choice":
            raise ValueError(f"Case {idx} ({q_key}): standard mode requires type='choice'")
        criteria = q_obj.get("criteria")
        if not isinstance(criteria, Mapping) or len(criteria) != 4:
            raise ValueError(
                f"Case {idx} ({q_key}): standard mode requires exactly 4 choice options"
            )

        pp = render_systemone_pointer_prompt(
            case["state"],
            q_obj,
            question_key=str(q_key),
            prompt_version=prompt_version,
        )
        encoded = encode_pointer_prompt(
            pp,
            tokenizer,
            max_prompt_tokens=max(max_tokens + 64, 4096),
            truncate_state=False,
        )
        tok_len = len(encoded.input_ids)
        if not (min_tokens <= tok_len <= max_tokens):
            raise ValueError(
                f"Case {idx}: encoded prompt length {tok_len} outside [{min_tokens}, {max_tokens}]"
            )
        lengths.append(tok_len)

    if abs(lang_counts["vi"] - lang_counts["en"]) > 1:
        raise ValueError(
            f"Standard mode requires balanced VI/EN language split, got {lang_counts}"
        )

    return {
        "count": len(cases),
        "lang_counts": lang_counts,
        "min_tokens": min(lengths),
        "max_tokens": max(lengths),
        "mean_tokens": round(sum(lengths) / len(lengths), 2),
    }


def validate_systemone_response(
    request_questions: Mapping[str, Mapping[str, Any]],
    body: Any,
) -> None:
    """Validate response schema and probability normalization after stopping the latency timer."""
    if not isinstance(body, Mapping) or not isinstance(body.get("answers"), Mapping):
        raise ValueError("Response JSON missing 'answers' object")
    answers = body["answers"]
    if set(answers.keys()) != set(request_questions.keys()):
        raise ValueError("Response answer keys do not match request question keys")

    for q_key, q_spec in request_questions.items():
        ans = answers[q_key]
        if not isinstance(ans, Mapping):
            raise ValueError(f"Answer for {q_key!r} is not an object")
        q_type = str(q_spec["type"])
        if ans.get("type") != q_type:
            raise ValueError(f"Answer type mismatch for {q_key!r}: {ans.get('type')!r} != {q_type!r}")
        if q_type == "noul":
            val = ans.get("noul")
            if not isinstance(val, (int, float)) or not math.isfinite(float(val)) or not (0.0 <= float(val) <= 1.0):
                raise ValueError(f"Invalid noul probability for {q_key!r}: {val!r}")
        else:
            probs = ans.get("probabilities")
            if not isinstance(probs, Mapping) or not probs:
                raise ValueError(f"Missing probabilities mapping for {q_key!r}")
            total = 0.0
            for pv in probs.values():
                if not isinstance(pv, (int, float)) or not math.isfinite(float(pv)) or float(pv) < -PROB_SUM_TOL:
                    raise ValueError(f"Invalid probability value for {q_key!r}: {pv!r}")
                total += float(pv)
            if abs(total - 1.0) > PROB_SUM_TOL:
                raise ValueError(f"Probabilities for {q_key!r} sum to {total:.6f}, expected 1.0")


def _parse_base_url(url: str) -> tuple[str, str, int, str]:
    parsed = urlparse(url if "://" in url else f"http://{url}")
    scheme = parsed.scheme or "http"
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    prefix = parsed.path.rstrip("/")
    if prefix.endswith("/v1/systemone"):
        prefix = prefix[: -len("/v1/systemone")]
    return scheme, host, int(port), prefix


def _make_connection(scheme: str, host: str, port: int, timeout_s: float) -> http.client.HTTPConnection:
    if scheme == "https":
        return http.client.HTTPSConnection(host, port, timeout=timeout_s)
    return http.client.HTTPConnection(host, port, timeout=timeout_s)


def discover_model_id(
    base_url: str,
    *,
    api_key: str | None = None,
    timeout_s: float = 10.0,
) -> str:
    """Query `GET /v1/models` and return the unique registered model ID."""
    scheme, host, port, prefix = _parse_base_url(base_url)
    headers: dict[str, str] = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    conn = _make_connection(scheme, host, port, timeout_s)
    try:
        conn.request("GET", f"{prefix}/v1/models", headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        if resp.status != 200:
            raise RuntimeError(f"GET /v1/models returned HTTP {resp.status}: {raw.decode('utf-8', 'replace')}")
        data = json.loads(raw.decode("utf-8"))
        models = data.get("models", [])
        if not isinstance(models, list) or len(models) != 1:
            ids = [m.get("id") for m in models if isinstance(m, Mapping)]
            raise RuntimeError(
                f"Expected exactly 1 model from /v1/models when --model is omitted, found {ids!r}"
            )
        return str(models[0]["id"])
    finally:
        conn.close()


def _parse_timings_header(header_val: str | None) -> dict[str, float] | None:
    if not header_val:
        return None
    try:
        parsed = json.loads(header_val)
        if isinstance(parsed, Mapping):
            return {str(k): float(v) for k, v in parsed.items() if isinstance(v, (int, float))}
    except Exception:
        return None
    return None


def _send_one_keepalive(
    conn: http.client.HTTPConnection | None,
    *,
    scheme: str,
    host: str,
    port: int,
    path: str,
    payload_bytes: bytes,
    questions_spec: Mapping[str, Mapping[str, Any]],
    headers: Mapping[str, str],
    timeout_s: float,
) -> tuple[http.client.HTTPConnection | None, float, int | None, bool, str | None, dict[str, float] | None, bool]:
    """Execute one HTTP/1.1 POST over a reusable connection.

    Returns `(conn, latency_ms, http_status, ok, error_msg, server_timings, opened_new_conn)`.
    """
    opened_new = False
    if conn is None or conn.sock is None:
        if conn is not None:
            conn.close()
        conn = _make_connection(scheme, host, port, timeout_s)
        opened_new = True

    t0 = time.perf_counter()
    try:
        conn.request("POST", path, body=payload_bytes, headers=dict(headers))
        resp = conn.getresponse()
        raw_body = resp.read()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        status = int(resp.status)
        timings = _parse_timings_header(resp.getheader("X-PieDecision-Timings-Ms"))
        will_close = bool(resp.will_close)
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if conn is not None:
            conn.close()
        return None, elapsed_ms, None, False, f"{type(exc).__name__}: {exc}", None, opened_new

    if will_close:
        conn.close()
        conn = None

    if status != 200:
        return conn, elapsed_ms, status, False, f"HTTP {status}", timings, opened_new

    try:
        parsed = json.loads(raw_body.decode("utf-8"))
        validate_systemone_response(questions_spec, parsed)
    except Exception as exc:
        return conn, elapsed_ms, status, False, f"Invalid response: {exc}", timings, opened_new

    return conn, elapsed_ms, status, True, None, timings, opened_new


def run_serial_benchmark(
    base_url: str,
    cases: Sequence[Mapping[str, Any]],
    *,
    model: str,
    warmup: int = 50,
    runs: int = 1000,
    api_key: str | None = None,
    timeout_s: float = 30.0,
    input_sha256: str | None = None,
    standard_stats: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run warm HTTP/1.1 keep-alive serial benchmark separating first_post, warmup, and runs."""
    if not cases:
        raise ValueError("cases must not be empty")
    if runs < 1:
        raise ValueError(f"runs must be >= 1, got {runs}")

    scheme, host, port, prefix = _parse_base_url(base_url)
    path = f"{prefix}/v1/systemone"
    headers: dict[str, str] = {
        "Content-Type": "application/json; charset=utf-8",
        "Connection": "keep-alive",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    encoded_payloads: list[tuple[bytes, Mapping[str, Mapping[str, Any]]]] = [
        (
            json.dumps(
                {
                    "model": model,
                    "state": case["state"],
                    "questions": case["questions"],
                },
                ensure_ascii=False,
            ).encode("utf-8"),
            case["questions"],
        )
        for case in cases
    ]

    conn: http.client.HTTPConnection | None = None
    try:
        # 1. Separate first POST over a fresh connection
        p0_bytes, p0_qs = encoded_payloads[0]
        conn, first_post_ms, first_status, first_ok, first_err, _, _ = _send_one_keepalive(
            None,
            scheme=scheme,
            host=host,
            port=port,
            path=path,
            payload_bytes=p0_bytes,
            questions_spec=p0_qs,
            headers=headers,
            timeout_s=timeout_s,
        )

        # 2. Warmup runs (separated from measured stats)
        warmup_ms: list[float] = []
        warmup_errors = 0
        for wi in range(int(warmup)):
            pb, qs = encoded_payloads[wi % len(encoded_payloads)]
            conn, dt_ms, _, ok, _, _, _ = _send_one_keepalive(
                conn,
                scheme=scheme,
                host=host,
                port=port,
                path=path,
                payload_bytes=pb,
                questions_spec=qs,
                headers=headers,
                timeout_s=timeout_s,
            )
            warmup_ms.append(dt_ms)
            if not ok:
                warmup_errors += 1

        # 3. Main measured runs
        all_ms: list[float] = []
        ok_ms: list[float] = []
        errors = 0
        new_conns = 0
        total_decisions_ok = 0
        server_timings: list[dict[str, float]] = []

        t_wall0 = time.perf_counter()
        for ri in range(int(runs)):
            pb, qs = encoded_payloads[ri % len(encoded_payloads)]
            conn, dt_ms, _, ok, _, srv_t, opened_new = _send_one_keepalive(
                conn,
                scheme=scheme,
                host=host,
                port=port,
                path=path,
                payload_bytes=pb,
                questions_spec=qs,
                headers=headers,
                timeout_s=timeout_s,
            )
            all_ms.append(dt_ms)
            if opened_new:
                new_conns += 1
            if ok:
                ok_ms.append(dt_ms)
                total_decisions_ok += len(qs)
            else:
                errors += 1
            if srv_t is not None:
                server_timings.append(srv_t)
        wall_s = max(1e-9, time.perf_counter() - t_wall0)
    finally:
        if conn is not None:
            conn.close()

    q_counts = sorted({len(c["questions"]) for c in cases})
    report: dict[str, Any] = {
        "mode": "serial",
        "model": model,
        "url": base_url,
        "unique_inputs": len(cases),
        "input_sha256": input_sha256 or compute_cases_sha256(cases),
        "questions_per_request": q_counts[0] if len(q_counts) == 1 else q_counts,
        "first_post_ms": round(first_post_ms, 3),
        "first_post_ok": first_ok,
        "first_post_status": first_status,
        "first_post_error": first_err,
        "warmup": {
            **summarize_latencies(warmup_ms),
            "errors": warmup_errors,
        },
        "all_attempts": summarize_latencies(all_ms),
        "successful": summarize_latencies(ok_ms),
        "errors": errors,
        "error_rate": round(errors / float(runs), 6),
        "new_connections_measured": new_conns,
        "valid_warm_run": bool(errors == 0 and new_conns == 0 and first_ok),
        "elapsed_s": round(wall_s, 4),
        "decisions_per_sec": round(total_decisions_ok / wall_s, 3),
        "server_timings_ms": _aggregate_server_timings(server_timings),
    }
    if standard_stats is not None:
        report["standard_validation"] = dict(standard_stats)
    return report


def run_open_loop_benchmark(
    base_url: str,
    cases: Sequence[Mapping[str, Any]],
    *,
    model: str,
    rate_rps: float,
    duration_s: float | None = None,
    runs: int | None = None,
    warmup: int = 10,
    api_key: str | None = None,
    timeout_s: float = 30.0,
    max_inflight: int = 64,
    arrival_pattern: str = "regular",
    seed: int = 17,
    log_jsonl: Path | None = None,
    input_sha256: str | None = None,
    standard_stats: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run an open-loop arrival-rate HTTP load test without coordinated omission."""
    if not cases:
        raise ValueError("cases must not be empty")
    if rate_rps <= 0.0:
        raise ValueError(f"rate_rps must be > 0, got {rate_rps}")
    if arrival_pattern not in ("regular", "poisson"):
        raise ValueError(f"Unsupported arrival_pattern={arrival_pattern!r}")
    if log_jsonl is not None and log_jsonl.exists():
        raise FileExistsError(f"Refusing to overwrite existing log file: {log_jsonl}")

    if runs is not None and runs > 0:
        n_requests = int(runs)
    elif duration_s is not None and duration_s > 0.0:
        n_requests = max(1, int(round(float(rate_rps) * float(duration_s))))
    else:
        raise ValueError("Open-loop mode requires either positive --runs or --duration-s")

    scheme, host, port, prefix = _parse_base_url(base_url)
    path = f"{prefix}/v1/systemone"
    headers: dict[str, str] = {
        "Content-Type": "application/json; charset=utf-8",
        "Connection": "close",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    encoded_payloads: list[tuple[bytes, Mapping[str, Mapping[str, Any]]]] = [
        (
            json.dumps(
                {
                    "model": model,
                    "state": case["state"],
                    "questions": case["questions"],
                },
                ensure_ascii=False,
            ).encode("utf-8"),
            case["questions"],
        )
        for case in cases
    ]

    # Warmup serially before open-loop schedule begins
    warmup_conn: http.client.HTTPConnection | None = None
    try:
        for wi in range(int(warmup)):
            pb, qs = encoded_payloads[wi % len(encoded_payloads)]
            warmup_conn, _, _, _, _, _, _ = _send_one_keepalive(
                warmup_conn,
                scheme=scheme,
                host=host,
                port=port,
                path=path,
                payload_bytes=pb,
                questions_spec=qs,
                headers={**headers, "Connection": "keep-alive"},
                timeout_s=timeout_s,
            )
    finally:
        if warmup_conn is not None:
            warmup_conn.close()

    # Precompute open-loop arrival offsets (seconds from t0)
    rng = random.Random(seed)
    offsets_s: list[float] = []
    acc = 0.0
    for i in range(n_requests):
        if arrival_pattern == "regular":
            offsets_s.append(i / float(rate_rps))
        else:
            if i > 0:
                acc += rng.expovariate(float(rate_rps))
            offsets_s.append(acc)

    inflight_lock = threading.Lock()
    inflight_cur = 0
    inflight_max = 0
    t0 = time.perf_counter()

    def _worker(req_id: int, sched_offset_s: float, case_idx: int) -> dict[str, Any]:
        nonlocal inflight_cur, inflight_max
        pb, qs = encoded_payloads[case_idx]
        sent_t = time.perf_counter()
        with inflight_lock:
            inflight_cur += 1
            at_send = inflight_cur
            if inflight_cur > inflight_max:
                inflight_max = inflight_cur

        status: int | None = None
        ok = False
        is_timeout = False
        err_msg: str | None = None
        srv_timings: dict[str, float] | None = None
        conn = _make_connection(scheme, host, port, timeout_s)
        try:
            conn.request("POST", path, body=pb, headers=dict(headers))
            resp = conn.getresponse()
            raw = resp.read()
            done_t = time.perf_counter()
            status = int(resp.status)
            srv_timings = _parse_timings_header(resp.getheader("X-PieDecision-Timings-Ms"))
            if status == 200:
                try:
                    validate_systemone_response(qs, json.loads(raw.decode("utf-8")))
                    ok = True
                except Exception as exc:
                    err_msg = f"Invalid response: {exc}"
            else:
                err_msg = f"HTTP {status}"
        except TimeoutError as exc:
            done_t = time.perf_counter()
            is_timeout = True
            err_msg = f"TimeoutError: {exc}"
        except Exception as exc:
            done_t = time.perf_counter()
            if "timed out" in str(exc).lower():
                is_timeout = True
            err_msg = f"{type(exc).__name__}: {exc}"
        finally:
            conn.close()
            with inflight_lock:
                inflight_cur -= 1

        sched_abs = t0 + sched_offset_s
        return {
            "req_id": req_id,
            "case_index": case_idx,
            "num_questions": len(qs),
            "scheduled_s": round(sched_offset_s, 6),
            "sent_s": round(sent_t - t0, 6),
            "done_s": round(done_t - t0, 6),
            "queue_delay_ms": round(max(0.0, (sent_t - sched_abs) * 1000.0), 3),
            "service_ms": round((done_t - sent_t) * 1000.0, 3),
            "e2e_ms": round(max(0.0, (done_t - sched_abs) * 1000.0), 3),
            "inflight_at_send": at_send,
            "status": status,
            "ok": ok,
            "timeout": is_timeout,
            "error": err_msg,
            "server_timings_ms": srv_timings,
        }

    futures: list[Future[dict[str, Any]]] = []
    with ThreadPoolExecutor(max_workers=max(1, int(max_inflight))) as pool:
        for req_id, off_s in enumerate(offsets_s):
            target = t0 + off_s
            now = time.perf_counter()
            if target > now:
                time.sleep(target - now)
            futures.append(pool.submit(_worker, req_id, off_s, req_id % len(encoded_payloads)))
        records = [f.result() for f in futures]
    wall_s = max(1e-9, time.perf_counter() - t0)

    if log_jsonl is not None:
        log_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with log_jsonl.open("x", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    all_e2e = [r["e2e_ms"] for r in records]
    all_svc = [r["service_ms"] for r in records]
    all_qdelay = [r["queue_delay_ms"] for r in records]
    ok_records = [r for r in records if r["ok"]]
    ok_e2e = [r["e2e_ms"] for r in ok_records]
    ok_svc = [r["service_ms"] for r in ok_records]
    errors = len(records) - len(ok_records)
    timeouts = sum(1 for r in records if r["timeout"])
    total_decisions_ok = sum(int(r["num_questions"]) for r in ok_records)
    srv_samples = [r["server_timings_ms"] for r in records if isinstance(r["server_timings_ms"], Mapping)]

    q_counts = sorted({len(c["questions"]) for c in cases})
    report: dict[str, Any] = {
        "mode": "open-loop",
        "arrival_pattern": arrival_pattern,
        "target_rate_rps": float(rate_rps),
        "model": model,
        "url": base_url,
        "unique_inputs": len(cases),
        "input_sha256": input_sha256 or compute_cases_sha256(cases),
        "questions_per_request": q_counts[0] if len(q_counts) == 1 else q_counts,
        "scheduled": n_requests,
        "sent": len(records),
        "completed": len(records),
        "succeeded": len(ok_records),
        "errors": errors,
        "timeouts": timeouts,
        "error_rate": round(errors / float(n_requests), 6),
        "max_inflight": inflight_max,
        "elapsed_s": round(wall_s, 4),
        "achieved_rps": round(len(records) / wall_s, 3),
        "decisions_per_sec": round(total_decisions_ok / wall_s, 3),
        "queue_delay_ms": summarize_latencies(all_qdelay),
        "all_attempts": {
            "e2e_ms": summarize_latencies(all_e2e),
            "service_ms": summarize_latencies(all_svc),
        },
        "successful": {
            "e2e_ms": summarize_latencies(ok_e2e),
            "service_ms": summarize_latencies(ok_svc),
        },
        "server_timings_ms": _aggregate_server_timings(srv_samples),
    }
    if standard_stats is not None:
        report["standard_validation"] = dict(standard_stats)
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="HTTP/1.1 serial & open-loop latency benchmark for POST /v1/systemone"
    )
    p.add_argument("--url", default="http://127.0.0.1:8000", help="Base URL of System One server")
    p.add_argument("--model", default="", help="Model ID (auto-discovered via /v1/models if omitted)")
    p.add_argument("--api-key", default="", help="Optional Bearer API key (or PIEDECISION_API_KEY env)")
    p.add_argument("--cases", default="", help="Optional UTF-8 JSONL cases file")
    p.add_argument("--tokenizer-dir", default="", help="Local tokenizer dir (required for --standard)")
    p.add_argument("--prompt-version", default=POINTER_PROMPT_VERSION)
    p.add_argument("--standard", action="store_true", help="Enforce Section 03 224-256 tok VI/EN standard")
    p.add_argument("--min-tokens", type=int, default=224)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--questions", type=int, default=1, help="Questions per request for built-in smoke cases")
    p.add_argument("--mode", choices=["serial", "open-loop"], default="serial")
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--runs", type=int, default=1000)
    p.add_argument("--rate", type=float, default=5.0, help="Target arrival rate req/s for --mode open-loop")
    p.add_argument("--duration-s", type=float, default=0.0, help="Optional open-loop duration in seconds (overrides --runs if > 0)")
    p.add_argument("--arrival-pattern", choices=["regular", "poisson"], default="regular")
    p.add_argument("--max-inflight", type=int, default=64)
    p.add_argument("--timeout-s", type=float, default=30.0)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--log-jsonl", default="", help="Optional path for anonymized open-loop request logs")
    p.add_argument("--out", required=True, help="Output JSON report path (refuses overwrite)")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    out_path = Path(args.out)
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output file: {out_path}")
    log_path = Path(args.log_jsonl) if args.log_jsonl else None
    if log_path is not None and log_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing log file: {log_path}")

    api_key = args.api_key.strip() or os.environ.get("PIEDECISION_API_KEY", "").strip() or None
    model_id = args.model.strip() or discover_model_id(
        args.url, api_key=api_key, timeout_s=args.timeout_s
    )

    if args.cases:
        cases, input_sha = load_cases_jsonl(Path(args.cases))
    else:
        cases = build_builtin_cases(questions_per_request=args.questions, count=40)
        input_sha = compute_cases_sha256(cases)

    standard_stats: dict[str, Any] | None = None
    if args.standard:
        if not args.tokenizer_dir:
            raise ValueError("--standard requires --tokenizer-dir matching the served model")
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)
        standard_stats = validate_standard_cases(
            cases,
            tok,
            min_tokens=args.min_tokens,
            max_tokens=args.max_tokens,
            prompt_version=args.prompt_version,
        )

    if args.mode == "serial":
        report = run_serial_benchmark(
            args.url,
            cases,
            model=model_id,
            warmup=args.warmup,
            runs=args.runs,
            api_key=api_key,
            timeout_s=args.timeout_s,
            input_sha256=input_sha,
            standard_stats=standard_stats,
        )
    else:
        use_duration = args.duration_s if args.duration_s > 0.0 else None
        use_runs = None if use_duration is not None else args.runs
        report = run_open_loop_benchmark(
            args.url,
            cases,
            model=model_id,
            rate_rps=args.rate,
            duration_s=use_duration,
            runs=use_runs,
            warmup=args.warmup,
            api_key=api_key,
            timeout_s=args.timeout_s,
            max_inflight=args.max_inflight,
            arrival_pattern=args.arrival_pattern,
            seed=args.seed,
            log_jsonl=log_path,
            input_sha256=input_sha,
            standard_stats=standard_stats,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("x", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    return report


if __name__ == "__main__":
    main()
