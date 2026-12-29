"""TDD tests for scripts/eval_pointer_v2.py (dual-hash JevBench compat, dev eval, latency, CLI)."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from scripts.analyze_jevbench import load_prompt_scores
from transformers import Qwen2Config, Qwen2Model

from piedecision.jevbench_eval import (
    make_cached_jevbench_callable,
    render_jevbench_prompt,
)
from piedecision.pointer_model import PieDecisionPointerConfig, PieDecisionPointerModel
from piedecision.pointer_prompts import (
    POINTER_PROMPT_VERSION,
    render_jevbench_pointer_prompt,
)
from piedecision.pointer_serve import PointerScoringBackend
from piedecision.schema import (
    ChoiceOption,
    ChoiceQuestion,
    DecisionSample,
    NoulQuestion,
    ScoreLevel,
    ScoreQuestion,
)


class _BoundedStubTokenizer:
    """Deterministic offline tokenizer stub whose token IDs stay within [0, vocab_size)."""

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
    batch_size: int = 4,
    max_batch_tokens: int = 16384,
    truncate_state: bool = True,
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


def test_collect_unique_jevbench_pointer_prompts_and_dual_hash_compat(tmp_path: Path) -> None:
    jb = pytest.importorskip("jevbench")
    from scripts.eval_pointer_v2 import (
        UniqueJevBenchPointerPrompt,
        collect_unique_jevbench_pointer_prompts,
        make_cached_pointer_jevbench_callable,
        serialize_jevbench_pointer_scores,
    )

    ups = collect_unique_jevbench_pointer_prompts("examples")
    assert len(ups) > 0
    assert all(isinstance(up, UniqueJevBenchPointerPrompt) for up in ups)
    assert len({up.pointer_prompt_hash for up in ups}) == len(ups)

    backend = _make_tiny_pointer_backend(batch_size=4, truncate_state=True)
    scored = backend.score_pointer_batch([up.pointer_prompt for up in ups])
    assert len(scored) == len(ups)

    out_path = tmp_path / "prompt_scores.jsonl.gz"
    serialize_jevbench_pointer_scores(ups, scored, out_path)
    assert out_path.is_file()

    with gzip.open(out_path, "rt", encoding="utf-8") as fh:
        raw_rows = [json.loads(line) for line in fh if line.strip()]
    assert len(raw_rows) == len(ups)
    for up, row in zip(ups, raw_rows, strict=True):
        assert row["prompt_hash"] == up.compat_a1_prompt_hash
        assert row["pointer_prompt_hash"] == up.pointer_prompt_hash
        assert row["prompt_version"] == POINTER_PROMPT_VERSION
        assert row["state_hash"] == up.state_hash
        assert row["question_type"] == up.question_type
        assert row["canonical_option_ids"] == list(up.pointer_prompt.canonical_option_ids)
        assert row["valid_mass"] == 1.0

    # Unmodified analyze_jevbench.load_prompt_scores + a1-v1 make_cached_jevbench_callable
    compat_lookup = load_prompt_scores(out_path)
    compat_fn = make_cached_jevbench_callable(compat_lookup, temperature_cal=1.0)
    compat_rep = jb.evaluate(
        jb.from_callable(compat_fn, name="piedecision-v2-compat"),
        suite="examples",
        cache=None,
        bootstrap=0,
        progress=False,
    )

    ptr_lookup = {up.pointer_prompt_hash: sr for up, sr in zip(ups, scored, strict=True)}
    ptr_fn = make_cached_pointer_jevbench_callable(ptr_lookup, temperature_cal=1.0)
    ptr_rep = jb.evaluate(
        jb.from_callable(ptr_fn, name="piedecision-v2-native"),
        suite="examples",
        cache=None,
        bootstrap=0,
        progress=False,
    )

    assert compat_rep.overall == pytest.approx(ptr_rep.overall, abs=1e-7)
    for dim_name, dim_val in ptr_rep.dimensions.items():
        assert compat_rep.dimensions[dim_name] == pytest.approx(dim_val, abs=1e-7)
    for cid, c_base in ptr_rep.result["bases"].items():
        for qid, p_map in c_base["base"].items():
            for opt_key, prob in p_map.items():
                assert compat_rep.result["bases"][cid]["base"][qid][opt_key] == pytest.approx(
                    prob, abs=1e-6
                )


def test_dual_hash_fallback_for_k_gt_26() -> None:
    from scripts.eval_pointer_v2 import compute_compat_a1_prompt_hash

    state = {"ticket": "large option set", "count": 30}
    q_30 = {
        "type": "choice",
        "instructions": "Select the matching intent",
        "criteria": {f"opt_{i}": f"Intent option {i}" for i in range(30)},
    }
    pp_30 = render_jevbench_pointer_prompt(state, q_30, question_key="big_q")
    compat_30 = compute_compat_a1_prompt_hash(state, q_30, pp_30, question_key="big_q")
    assert compat_30 == pp_30.prompt_hash

    q_10 = {
        "type": "choice",
        "instructions": "Pick one of 10",
        "criteria": {f"opt_{i}": f"Option {i}" for i in range(10)},
    }
    pp_10 = render_jevbench_pointer_prompt(state, q_10, question_key="mid_q")
    compat_10 = compute_compat_a1_prompt_hash(state, q_10, pp_10, question_key="mid_q")
    assert compat_10 != pp_10.prompt_hash

    q_3 = {
        "type": "choice",
        "instructions": "Pick one",
        "criteria": {"a": "Alpha", "b": "Beta", "c": "Gamma"},
    }
    pp_3 = render_jevbench_pointer_prompt(state, q_3, question_key="small_q")
    compat_3 = compute_compat_a1_prompt_hash(state, q_3, pp_3, question_key="small_q")
    assert compat_3 == render_jevbench_prompt(state, q_3, question_key="small_q").prompt_hash
    assert compat_3 != pp_3.prompt_hash


def test_eval_pointer_v2_cli_parse() -> None:
    from scripts.eval_pointer_v2 import parse_args

    args = parse_args(["--model", "runs/p2_0_8b"])
    assert args.model == "runs/p2_0_8b"
    assert args.max_prompt_tokens == 16384
    assert args.max_batch_tokens == 16384
    assert args.benchmark == "all"
    assert args.jevbench_suite == "jevbench-240"
    assert args.device == "auto"
    assert args.tpu_static_shapes is None

    args_tpu = parse_args(
        [
            "--model",
            "runs/p2_0_8b",
            "--device",
            "tpu",
            "--tpu-static-shapes",
            "--tpu-seq-buckets",
            "256,512,1024",
            "--tpu-k-buckets",
            "8,16",
        ]
    )
    assert args_tpu.device == "tpu"
    assert args_tpu.tpu_static_shapes is True
    assert args_tpu.tpu_seq_buckets == "256,512,1024"
    assert args_tpu.tpu_k_buckets == "8,16"
    assert args_tpu.auto_calibrate is False

    args_cal = parse_args(
        ["--model", "runs/p2_0_8b", "--cal-fit-jsonl", "cal.jsonl", "--auto-calibrate"]
    )
    assert args_cal.cal_fit_jsonl == "cal.jsonl"
    assert args_cal.auto_calibrate is True


def test_eval_pointer_v2_dev_eval_and_main_latency_stats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import eval_pointer_v2

    dev_path = tmp_path / "dev.jsonl"
    samples = [
        DecisionSample(
            sample_id="s_choice_en",
            group_id="g1",
            split="dev",
            schema_family="novel_dev_finance_dispute",
            schema_id="novel_dev_finance_dispute:v1",
            state_lang="en",
            question_lang="en",
            option_lang="en",
            state={"amount": 100},
            question=ChoiceQuestion(
                type="choice",
                instructions="Select action",
                options=[
                    ChoiceOption(id="refund", description="Refund"),
                    ChoiceOption(id="deny", description="Deny"),
                ],
            ),
            gold_id="refund",
        ),
        DecisionSample(
            sample_id="s_noul_vi",
            group_id="g2",
            split="dev",
            schema_family="novel_dev_kyc_approved",
            schema_id="novel_dev_kyc_approved:v1",
            state_lang="vi",
            question_lang="vi",
            option_lang="vi",
            state={"verified": True},
            question=NoulQuestion(type="noul", instructions="Is KYC approved?"),
            gold_id="true",
        ),
        DecisionSample(
            sample_id="s_score_en",
            group_id="g3",
            split="dev",
            schema_family="novel_dev_vendor_maturity",
            schema_id="novel_dev_vendor_maturity:v1",
            state_lang="en",
            question_lang="en",
            option_lang="en",
            state={"uptime": 0.99},
            question=ScoreQuestion(
                type="score",
                instructions="Rate reliability",
                levels=[
                    ScoreLevel(value=0, description="Poor"),
                    ScoreLevel(value=1, description="Fair"),
                    ScoreLevel(value=2, description="Good"),
                ],
            ),
            gold_id="2",
        ),
    ]
    dev_path.write_text(
        "\n".join(s.model_dump_json() for s in samples) + "\n",
        encoding="utf-8",
    )

    backend = _make_tiny_pointer_backend(batch_size=2, truncate_state=True)
    captured_kwargs: dict[str, Any] = {}

    def _fake_from_pretrained(model_dir: str | Path, **kwargs: Any) -> PointerScoringBackend:
        captured_kwargs["model_dir"] = str(model_dir)
        captured_kwargs.update(kwargs)
        return backend

    monkeypatch.setattr(eval_pointer_v2.PointerScoringBackend, "from_pretrained", _fake_from_pretrained)

    out_root = tmp_path / "runs"
    eval_pointer_v2.main(
        [
            "--model",
            "dummy/ckpt",
            "--tag",
            "unit_test",
            "--benchmark",
            "dev",
            "--dev-jsonl",
            str(dev_path),
            "--out-root",
            str(out_root),
            "--batch-size",
            "2",
        ]
    )
    assert captured_kwargs["truncate_state"] is True
    assert captured_kwargs["max_prompt_tokens"] == 16384
    assert captured_kwargs["max_batch_tokens"] == 16384

    summary = json.loads((out_root / "dev" / "unit_test" / "summary.json").read_text(encoding="utf-8"))
    assert "six_cell_nll" in summary
    assert np.isfinite(summary["six_cell_nll"])
    lat = summary["latency"]
    assert lat["p50_ms"] > 0.0
    assert lat["p95_ms"] >= lat["p50_ms"]
    assert lat["decisions_per_sec"] > 0.0

    # End-to-end auto-calibration on cal_fit_jsonl writes calibration_fit.json and applies T_cal
    eval_pointer_v2.main(
        [
            "--model",
            "dummy/ckpt",
            "--tag",
            "unit_test_cal",
            "--benchmark",
            "dev",
            "--dev-jsonl",
            str(dev_path),
            "--cal-fit-jsonl",
            str(dev_path),
            "--auto-calibrate",
            "--out-root",
            str(out_root),
            "--batch-size",
            "2",
        ]
    )
    cal_file = out_root / "calibration" / "unit_test_cal" / "calibration_fit.json"
    assert cal_file.is_file()
    cal_data = json.loads(cal_file.read_text(encoding="utf-8"))
    assert 0.5 <= float(cal_data["temperature"]) <= 2.5
    assert cal_data["nll_after"] <= cal_data["nll_before"] + 1e-6
