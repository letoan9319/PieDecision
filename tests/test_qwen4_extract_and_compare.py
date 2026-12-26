"""TDD tests for Qwen4-35B-A3B BF16 Colab G4 extraction helpers and teacher comparison."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from piedecision.config import load_models_config
from piedecision.data import write_teacher_shard_atomic
from piedecision.schema import (
    ChoiceOption,
    ChoiceQuestion,
    DecisionSample,
    NoulQuestion,
    ScoreLevel,
    ScoreQuestion,
)


class _FakeQwen4Tokenizer:
    """Minimal Qwen4-like tokenizer enforcing reasoning_effort + tokenize=True protocol tokens."""

    eos_token_id = 151645
    unk_token_id = 0

    def __init__(self, *, post_think_newlines: str = "\n\n") -> None:
        self.post_think_newlines = post_think_newlines
        self.calls: list[dict[str, Any]] = []
        self._vocab = {
            "<|im_start|>": 151644,
            "<|im_end|>": 151645,
            "<think>": 151667,
            "</think>": 151668,
            "\n": 198,
            "\n\n": 271,
            "A": 32,
            "B": 33,
            "C": 34,
            "1": 16,
            "2": 17,
            "user": 872,
            "assistant": 77091,
            "prompt": 1001,
        }

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._vocab.get(token, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._vocab:
            return [self._vocab[text]]
        if text == "\n\n":
            return [271]
        if text == "\n":
            return [198]
        # Deliberately break control tokens if someone mistakenly re-encodes strings!
        if "<|im_start|>" in text or "<think>" in text:
            return [999, 998, 997]
        return [100 + (ord(ch) % 50) for ch in text]

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs: Any,
    ) -> Any:
        self.calls.append({"tokenize": tokenize, "kwargs": dict(kwargs)})
        if "enable_thinking" in kwargs:
            raise TypeError("Qwen4 chat template does not accept enable_thinking")
        effort = kwargs.get("reasoning_effort", "high")
        if effort == "off":
            text = f"<|im_start|>user\nprompt<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>{self.post_think_newlines}"
            nl_ids = [271] if self.post_think_newlines == "\n\n" else [198]
            ids = [151644, 872, 198, 1001, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, *nl_ids]
        else:
            text = "<|im_start|>user\nprompt<|im_end|>\n<|im_start|>assistant\n<think>\n"
            ids = [151644, 872, 198, 1001, 151645, 198, 151644, 77091, 198, 151667, 198]
        if tokenize:
            # Return BatchEncoding-like dict to verify mapping extraction
            return {"input_ids": ids, "attention_mask": [1] * len(ids)}
        return text


def test_models_config_pins_qwen4_35b_a3b_bf16() -> None:
    cfg = load_models_config()
    assert "qwen4_35b_a3b_bf16" in cfg["models"]
    spec = cfg["models"]["qwen4_35b_a3b_bf16"]
    assert spec["repo_id"] == "Qwen/Qwen4-35B-A3B"
    assert spec["revision"] == "c93e56b88723044caa5fb44d752795e41f7a0cc8"
    assert spec["dtype"] == "bfloat16"
    assert spec["trust_remote_code"] is True
    assert spec["tokenizer_backend"] == "qwen4_tiktoken"
    assert spec["thinking_disable_kwargs"]["reasoning_effort"] == "off"
    assert spec["thinking_enable_kwargs"]["reasoning_effort"] == "low"


def test_qwen4_prefix_and_close_think_token_assembly() -> None:
    from scripts.label_teacher_local import (
        assemble_stage2_token_ids,
        build_chat_prefix_ids,
        build_vllm_engine_kwargs,
        detect_teacher_family,
        resolve_close_think_token_ids,
    )

    assert detect_teacher_family("Qwen/Qwen4-35B-A3B") == "qwen4"
    assert detect_teacher_family("Qwen/Qwen4-35B-A3B-FP8") == "qwen4"
    assert detect_teacher_family("Qwen/Qwen3.8-27B") == "qwen3"

    tok = _FakeQwen4Tokenizer(post_think_newlines="\n\n")

    # 1. Fast mode uses reasoning_effort="off" + tokenize=True authoritative control token IDs
    fast_ids, fast_kw = build_chat_prefix_ids(
        tok, "Classify this text", teacher_family="qwen4", enable_thinking=False
    )
    assert fast_kw == {"reasoning_effort": "off"}
    assert fast_ids[0] == 151644  # <|im_start|> intact (not broken by string re-encode!)
    assert fast_ids[-2:] == [151668, 271]  # </think>\n\n

    # 2. Thinking mode uses reasoning_effort="low"
    think_ids, think_kw = build_chat_prefix_ids(
        tok,
        "Classify this text",
        teacher_family="qwen4",
        enable_thinking=True,
        reasoning_effort="low",
    )
    assert think_kw == {"reasoning_effort": "low"}
    assert think_ids[-2:] == [151667, 198]  # <think>\n

    # 3. Close-think separator matches the official Qwen4 template tail (</think>\n\n)
    close_ids = resolve_close_think_token_ids(tok, teacher_family="qwen4")
    assert close_ids == [151668, 271]

    # 4. Stage 2 assembly strips trailing EOS/close-think and NEVER truncates close_think_ids
    long_thought = list(range(500, 560)) + [151668, 151645]
    assembled = assemble_stage2_token_ids(
        prefix_ids=think_ids,
        thought_token_ids=long_thought,
        close_think_ids=close_ids,
        max_model_len=25,
        eos_token_id=tok.eos_token_id,
    )
    assert len(assembled) == 24  # max_model_len - 1 room for scored option token
    assert assembled[: len(think_ids)] == think_ids
    assert assembled[-len(close_ids) :] == close_ids

    # 5. vLLM kwargs builder enforces BF16 + trust_remote_code for Qwen4 BF16 and filters safely
    v_kw = build_vllm_engine_kwargs(
        teacher="Qwen/Qwen4-35B-A3B",
        revision="c93e56b88723044caa5fb44d752795e41f7a0cc8",
        dtype="bfloat16",
        quantization="",
        max_model_len=3072,
        max_num_seqs=16,
        gpu_memory_utilization=0.90,
        kv_cache_dtype="auto",
        trust_remote_code=True,
        supported_params={
            "model",
            "revision",
            "dtype",
            "trust_remote_code",
            "language_model_only",
            "max_model_len",
            "max_num_seqs",
            "gpu_memory_utilization",
            "enable_prefix_caching",
            "logprobs_mode",
            "kv_cache_dtype",
        },
    )
    assert v_kw["dtype"] == "bfloat16"
    assert v_kw["trust_remote_code"] is True
    assert v_kw["language_model_only"] is True
    assert v_kw["revision"] == "c93e56b88723044caa5fb44d752795e41f7a0cc8"


class _FakeQwen38Tokenizer:
    """Minimal Qwen3.8-27B tokenizer matching the official enable_thinking Jinja template."""

    eos_token_id = 151645
    unk_token_id = 0

    def convert_tokens_to_ids(self, token: str) -> int:
        return {"<think>": 151667, "</think>": 151668}.get(token, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return {"\n\n": [271], "\n": [198], "A": [32], "B": [33]}.get(text, [101])

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs: Any,
    ) -> Any:
        if "reasoning_effort" in kwargs:
            raise TypeError("Qwen3.8 chat template uses enable_thinking, not reasoning_effort")
        if kwargs.get("enable_thinking", True) is False:
            if tokenize:
                return [151644, 872, 198, 1001, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271]
            return "<|im_start|>user\nprompt<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        if tokenize:
            return [151644, 872, 198, 1001, 151645, 198, 151644, 77091, 198, 151667, 198]
        return "<|im_start|>user\nprompt<|im_end|>\n<|im_start|>assistant\n<think>\n"


def test_qwen38_bf16_a100_prefix_close_think_and_vllm_kwargs() -> None:
    from scripts.label_teacher_local import (
        assemble_stage2_token_ids,
        build_chat_prefix_ids,
        build_vllm_engine_kwargs,
        resolve_close_think_token_ids,
    )

    tok = _FakeQwen38Tokenizer()
    fast_ids, fast_kw = build_chat_prefix_ids(tok, "Score 1-5", teacher_family="qwen3", enable_thinking=False)
    assert fast_kw == {"enable_thinking": False}
    assert fast_ids[-2:] == [151668, 271]

    think_ids, think_kw = build_chat_prefix_ids(tok, "Score 1-5", teacher_family="qwen3", enable_thinking=True)
    assert think_kw == {"enable_thinking": True}
    assert think_ids[-2:] == [151667, 198]

    close_ids = resolve_close_think_token_ids(tok, teacher_family="qwen3")
    assert close_ids == [151668, 271]

    stage2 = assemble_stage2_token_ids(
        prefix_ids=think_ids,
        thought_token_ids=[200, 201, 202, 151668],
        close_think_ids=close_ids,
        max_model_len=3072,
        eos_token_id=tok.eos_token_id,
    )
    assert stage2 == think_ids + [200, 201, 202] + [151668, 271]

    v_kw = build_vllm_engine_kwargs(
        teacher="Qwen/Qwen3.8-27B",
        revision="37561816e66b5b9153b1b64c10968c18c1e6f4a0",
        dtype="bfloat16",
        max_model_len=3072,
        max_num_seqs=16,
        gpu_memory_utilization=0.92,
        trust_remote_code=False,
        supported_params={
            "revision",
            "dtype",
            "trust_remote_code",
            "language_model_only",
            "max_model_len",
            "max_num_seqs",
            "gpu_memory_utilization",
            "enable_prefix_caching",
            "logprobs_mode",
            "kv_cache_dtype",
        },
    )
    assert v_kw["dtype"] == "bfloat16"
    assert v_kw["trust_remote_code"] is False
    assert v_kw["language_model_only"] is True
    assert v_kw["revision"] == "37561816e66b5b9153b1b64c10968c18c1e6f4a0"


def test_compare_teachers_evaluates_and_compares_qwen4_vs_qwen38(tmp_path: Path) -> None:
    from scripts.compare_teachers import compare_teacher_reports, evaluate_teacher_predictions
    from scripts.label_teacher_local import build_teacher_label_row, compute_job_config_hash

    samples = [
        DecisionSample(
            sample_id="s_choice",
            group_id="g1",
            split="dev",
            schema_family="test_choice",
            schema_id="sc1",
            state_lang="en",
            question_lang="en",
            option_lang="en",
            state={"text": "Customer requests a refund."},
            question=ChoiceQuestion(
                instructions="Choose intent",
                options=[
                    ChoiceOption(id="refund", description="Refund"),
                    ChoiceOption(id="cancel", description="Cancel"),
                ],
            ),
            gold_id="refund",
        ),
        DecisionSample(
            sample_id="s_noul",
            group_id="g2",
            split="dev",
            schema_family="test_noul",
            schema_id="sn1",
            state_lang="en",
            question_lang="en",
            option_lang="en",
            state={"text": "The package arrived damaged."},
            question=NoulQuestion(instructions="Was the package damaged?"),
            gold_id="true",
        ),
        DecisionSample(
            sample_id="s_score",
            group_id="g3",
            split="dev",
            schema_family="test_score",
            schema_id="ss1",
            state_lang="en",
            question_lang="en",
            option_lang="en",
            state={"text": "Great service!"},
            question=ScoreQuestion(
                instructions="Rate 1-3",
                levels=[
                    ScoreLevel(value=1, description="Poor"),
                    ScoreLevel(value=2, description="Neutral"),
                    ScoreLevel(value=3, description="Great"),
                ],
            ),
            gold_id="3",
        ),
    ]

    # Write Qwen4 multi-permutation Parquet shards (2 perms per sample) using real builder + atomic writer
    q4_dir = tmp_path / "qwen4_dev"
    q4_rows = [
        build_teacher_label_row(
            samples[0],
            option_ids=["refund", "cancel"],
            codes_by_option=["A", "B"],
            logp_vocab=[math.log(0.90), math.log(0.08)],
            valid_mass=0.98,
            teacher_run_id="Qwen/Qwen4-35B-A3B@bf16#fast_p2",
            permutation=0,
            prompt_hash="hash-c-0",
        ),
        build_teacher_label_row(
            samples[0],
            option_ids=["refund", "cancel"],
            codes_by_option=["B", "A"],
            logp_vocab=[math.log(0.88), math.log(0.10)],
            valid_mass=0.98,
            teacher_run_id="Qwen/Qwen4-35B-A3B@bf16#fast_p2",
            permutation=1,
            prompt_hash="hash-c-1",
        ),
        build_teacher_label_row(
            samples[1],
            option_ids=["true", "false"],
            codes_by_option=["A", "B"],
            logp_vocab=[math.log(0.92), math.log(0.06)],
            valid_mass=0.98,
            teacher_run_id="Qwen/Qwen4-35B-A3B@bf16#fast_p2",
            permutation=0,
            prompt_hash="hash-n-0",
        ),
        build_teacher_label_row(
            samples[2],
            option_ids=["1", "2", "3"],
            codes_by_option=["1", "2", "3"],
            logp_vocab=[math.log(0.05), math.log(0.15), math.log(0.78)],
            valid_mass=0.98,
            teacher_run_id="Qwen/Qwen4-35B-A3B@bf16#fast_p2",
            permutation=0,
            prompt_hash="hash-s-0",
        ),
    ]
    write_teacher_shard_atomic(
        q4_rows,
        q4_dir / "shard_00000.parquet",
        config_hash=compute_job_config_hash({"teacher": "Qwen/Qwen4-35B-A3B", "dtype": "bfloat16"}),
    )

    # Write Qwen3.8 reference JSONL (inline teacher field, 2/3 correct: misses s_score)
    q38_jsonl = tmp_path / "dev_with_qwen38.jsonl"
    q38_lps = {
        "s_choice": [math.log(0.85), math.log(0.13)],
        "s_noul": [math.log(0.80), math.log(0.18)],
        "s_score": [math.log(0.10), math.log(0.55), math.log(0.33)],
    }
    with q38_jsonl.open("w", encoding="utf-8") as fh:
        for s in samples:
            row = s.model_dump()
            row["teacher"] = {"teacher_logp_vocab": q38_lps[s.sample_id], "valid_mass": 0.98}
            fh.write(json.dumps(row) + "\n")

    rep_q4 = evaluate_teacher_predictions(samples, parquet_dir=q4_dir, name="Qwen4-35B-A3B-BF16")
    rep_q38 = evaluate_teacher_predictions(samples, inline_jsonl=q38_jsonl, name="Qwen3.8-27B")

    assert rep_q4["overall"]["accuracy"] == pytest.approx(1.0)
    assert rep_q38["overall"]["accuracy"] == pytest.approx(2.0 / 3.0)
    assert rep_q4["overall"]["brier"] < rep_q38["overall"]["brier"]
    assert rep_q4["overall"]["mean_valid_mass"] == pytest.approx(0.98, abs=1e-4)

    cmp = compare_teacher_reports(rep_q4, rep_q38)
    assert cmp["overlap_count"] == 3
    assert cmp["delta_accuracy"] == pytest.approx(1.0 / 3.0)
    assert cmp["top1_agreement"] == pytest.approx(2.0 / 3.0)
    assert cmp["mean_tv"] > 0.0
    assert np.isfinite(cmp["median_tv"])
