"""Tests for scripts/train_pointer_v2.py (v2-Pointer two-phase trainer)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scripts.colab_train_student import load_samples_and_inline_teachers
from scripts.train_pointer_v2 import (
    build_pointer_optimizer_and_scheduler,
    compute_two_phase_schedule,
    filter_degenerate_pointer_samples,
    run_pointer_training_loop,
)
from transformers import Qwen2Config, Qwen2Model

from piedecision.pointer_model import PieDecisionPointerConfig, PieDecisionPointerModel
from piedecision.schema import (
    ChoiceOption,
    ChoiceQuestion,
    DecisionSample,
    NoulQuestion,
    ScoreLevel,
    ScoreQuestion,
)


class _DummyTokenizer:
    """Minimal deterministic tokenizer for fast CPU pointer trainer tests."""

    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.padding_side = "right"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if not text:
            return []
        return [2 + (ord(ch) % (self.vocab_size - 4)) for ch in text]

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        del tokenize, add_generation_prompt, enable_thinking
        content = messages[0]["content"]
        return f"<|user|>\n{content}\n<|assistant|>\n"

    def save_pretrained(self, save_directory: str) -> None:
        out = Path(save_directory)
        out.mkdir(parents=True, exist_ok=True)
        (out / "dummy_tokenizer.json").write_text(
            json.dumps({"vocab_size": self.vocab_size}),
            encoding="utf-8",
        )


def _tiny_pointer_model(hidden_size: int = 32, vocab_size: int = 128) -> PieDecisionPointerModel:
    torch.manual_seed(7)
    cfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    backbone = Qwen2Model(cfg)
    p_cfg = PieDecisionPointerConfig(
        base_model="tiny-qwen2-test",
        hidden_size=hidden_size,
        proj_dim=16,
        residual_dim=16,
        max_prompt_tokens=512,
        train_mode="full",
    )
    return PieDecisionPointerModel(backbone=backbone, config=p_cfg)


def _make_choice_sample(
    sample_id: str,
    *,
    group_id: str = "g_choice",
    schema_family: str = "routing",
    state_lang: str = "en",
    option_ids: list[str] | None = None,
    gold_id: str = "a",
    metadata: dict[str, Any] | None = None,
) -> DecisionSample:
    ids = option_ids or ["a", "b", "c"]
    return DecisionSample(
        sample_id=sample_id,
        group_id=group_id,
        schema_id=f"{schema_family}.v1",
        schema_family=schema_family,
        split="train_pilot",
        state_lang=state_lang,
        question_lang="en",
        option_lang="en",
        state={"ticket": sample_id, "priority": "high"},
        question=ChoiceQuestion(
            instructions="Choose the best route.",
            options=[ChoiceOption(id=oid, description=f"Route {oid}") for oid in ids],
        ),
        gold_id=gold_id,
        metadata=metadata or {},
    )


def _make_noul_sample(
    sample_id: str,
    *,
    group_id: str = "g_noul",
    schema_family: str = "approval",
    state_lang: str = "en",
    gold_id: str = "true",
    metadata: dict[str, Any] | None = None,
) -> DecisionSample:
    return DecisionSample(
        sample_id=sample_id,
        group_id=group_id,
        schema_id=f"{schema_family}.v1",
        schema_family=schema_family,
        split="train_pilot",
        state_lang=state_lang,
        question_lang="en",
        option_lang="en",
        state={"doc": sample_id, "verified": True},
        question=NoulQuestion(instructions="Approve this document?"),
        gold_id=gold_id,
        metadata=metadata or {},
    )


def _make_score_sample(
    sample_id: str,
    *,
    group_id: str = "g_score",
    schema_family: str = "quality",
    state_lang: str = "en",
    gold_id: str = "1",
    metadata: dict[str, Any] | None = None,
) -> DecisionSample:
    return DecisionSample(
        sample_id=sample_id,
        group_id=group_id,
        schema_id=f"{schema_family}.v1",
        schema_family=schema_family,
        split="train_pilot",
        state_lang=state_lang,
        question_lang="en",
        option_lang="en",
        state={"item": sample_id, "score_hint": 1},
        question=ScoreQuestion(
            instructions="Rate quality from 0 to 2.",
            levels=[
                ScoreLevel(value=0, description="Poor"),
                ScoreLevel(value=1, description="Fair"),
                ScoreLevel(value=2, description="Great"),
            ],
        ),
        gold_id=gold_id,
        metadata=metadata or {},
    )


def test_filter_degenerate_pointer_samples_drops_only_score_perm_pairs() -> None:
    samples = [
        _make_score_sample("s_base"),
        _make_score_sample(
            "s_perm",
            metadata={"b2_pair": {"base_sample_id": "s_base", "pair_kind": "permutation_equivariant"}},
        ),
        _make_score_sample(
            "s_merge",
            metadata={
                "b2_pair": {
                    "base_sample_id": "s_base",
                    "pair_kind": "partition_merge",
                    "merge_groups": [[0, 1], [2]],
                }
            },
        ),
        _make_noul_sample(
            "s_marg",
            metadata={
                "b2_pair": {
                    "base_sample_id": "s_base",
                    "pair_kind": "marginal_event",
                    "event_mask": [False, False, True],
                }
            },
        ),
        _make_choice_sample("c_base"),
        _make_choice_sample(
            "c_perm",
            metadata={"b2_pair": {"base_sample_id": "c_base", "pair_kind": "permutation_equivariant"}},
        ),
        _make_choice_sample(
            "c_sub",
            option_ids=["a", "b"],
            metadata={
                "b2_pair": {
                    "base_sample_id": "c_base",
                    "pair_kind": "subset_renorm",
                    "keep_indices": [0, 1],
                }
            },
        ),
        _make_noul_sample(
            "n_perm",
            metadata={"b2_pair": {"base_sample_id": "n_base", "pair_kind": "permutation_equivariant"}},
        ),
    ]

    filtered, stats = filter_degenerate_pointer_samples(samples)
    kept_ids = [s.sample_id for s in filtered]
    assert kept_ids == ["s_base", "s_merge", "s_marg", "c_base", "c_perm", "c_sub", "n_perm"]
    assert stats == {"total_in": 8, "dropped_score_perm": 1, "total_out": 7}

    real_path = Path("data/exports/v1_3_bundle/datasets/v1_3/train_full_b2_plus_pure10k.jsonl")
    if real_path.is_file():
        real_samples, _ = load_samples_and_inline_teachers(real_path)
        real_filtered, real_stats = filter_degenerate_pointer_samples(real_samples)
        assert real_stats["total_in"] == 15444
        assert real_stats["dropped_score_perm"] == 354
        assert real_stats["total_out"] == 15090
        assert len(real_filtered) == 15090


def test_compute_two_phase_schedule_and_differential_optimizer() -> None:
    sched = compute_two_phase_schedule(100, warmup_fraction=0.10)
    assert sched == {"phase1_steps": 10, "phase2_steps": 90, "total_steps": 100}

    sched_override = compute_two_phase_schedule(100, warmup_fraction=0.10, warmup_steps_override=15)
    assert sched_override == {"phase1_steps": 15, "phase2_steps": 85, "total_steps": 100}

    model = _tiny_pointer_model()
    embed_weight = model.get_embed_tokens().weight

    # Phase 1: backbone frozen, only head + marker_embeddings trainable, split decay vs no_decay
    model.set_backbone_trainable(False)
    opt_p1, sched_p1 = build_pointer_optimizer_and_scheduler(
        model,
        phase=1,
        lr_head=1e-3,
        lr_backbone=2e-5,
        weight_decay=0.01,
        total_phase_steps=10,
    )
    assert {g["initial_lr"] for g in opt_p1.param_groups} == {1e-3}
    assert any(g["weight_decay"] == 0.0 for g in opt_p1.param_groups)
    assert any(g["weight_decay"] == 0.01 for g in opt_p1.param_groups)
    assert not embed_weight.requires_grad
    p1_param_ids = {id(p) for g in opt_p1.param_groups for p in g["params"]}
    assert p1_param_ids == {id(p) for p in model.head.parameters()}
    # Scalar gates (log_scale) and 1D norm weights must receive weight_decay == 0.0
    no_decay_p1_ids = {
        id(p) for g in opt_p1.param_groups if g["weight_decay"] == 0.0 for p in g["params"]
    }
    assert id(model.head.log_scale) in no_decay_p1_ids
    assert id(model.head.norm_q.weight) in no_decay_p1_ids
    assert sched_p1 is not None

    # Phase 2: non-embedding backbone trainable, base embed_tokens still frozen, differential LRs
    model.set_backbone_trainable(True)
    opt_p2, sched_p2 = build_pointer_optimizer_and_scheduler(
        model,
        phase=2,
        lr_head=3e-4,
        lr_backbone=2e-5,
        weight_decay=0.01,
        total_phase_steps=90,
    )
    assert not embed_weight.requires_grad
    lrs = sorted({g["initial_lr"] for g in opt_p2.param_groups})
    assert lrs == [2e-5, 3e-4]
    all_p2_param_ids = {id(p) for g in opt_p2.param_groups for p in g["params"]}
    assert id(embed_weight) not in all_p2_param_ids
    assert {id(p) for p in model.head.parameters()}.issubset(all_p2_param_ids)
    assert sched_p2 is not None


def test_train_pointer_v2_two_phase_and_resume_smoke(tmp_path: Path) -> None:
    tokenizer = _DummyTokenizer(vocab_size=128)
    model = _tiny_pointer_model(hidden_size=32, vocab_size=128)
    embed_before = model.get_embed_tokens().weight.detach().clone()

    # Build 16 synthetic train samples covering choice, noul, score + coupled subset_renorm & permutation_equivariant
    train_samples: list[DecisionSample] = []
    teacher_logp: dict[str, list[float]] = {}

    for i in range(4):
        base_id = f"ch_base_{i}"
        train_samples.append(_make_choice_sample(base_id, group_id=f"gc_{i}", gold_id="a"))
        teacher_logp[base_id] = [float(np.log(0.7)), float(np.log(0.2)), float(np.log(0.1))]

        perm_id = f"ch_perm_{i}"
        train_samples.append(
            _make_choice_sample(
                perm_id,
                group_id=f"gc_{i}",
                gold_id="a",
                metadata={
                    "b2_pair": {
                        "base_sample_id": base_id,
                        "pair_kind": "permutation_equivariant",
                        "permutation_offset": 1,
                    }
                },
            )
        )

    for i in range(2):
        base_id = f"ch_sub_base_{i}"
        train_samples.append(_make_choice_sample(base_id, group_id=f"gs_{i}", gold_id="b"))
        teacher_logp[base_id] = [float(np.log(0.2)), float(np.log(0.6)), float(np.log(0.2))]

        sub_id = f"ch_sub_{i}"
        train_samples.append(
            _make_choice_sample(
                sub_id,
                group_id=f"gs_{i}",
                option_ids=["a", "b"],
                gold_id="b",
                metadata={
                    "b2_pair": {
                        "base_sample_id": base_id,
                        "pair_kind": "subset_renorm",
                        "keep_indices": [0, 1],
                    }
                },
            )
        )

    for i in range(2):
        nid = f"noul_{i}"
        train_samples.append(_make_noul_sample(nid, group_id=f"gn_{i}", gold_id="true"))
        teacher_logp[nid] = [float(np.log(0.8)), float(np.log(0.2))]

    for i in range(2):
        sid = f"score_{i}"
        train_samples.append(_make_score_sample(sid, group_id=f"gsc_{i}", gold_id="2"))
        teacher_logp[sid] = [float(np.log(0.1)), float(np.log(0.2)), float(np.log(0.7))]

    assert len(train_samples) == 16

    # Minimal 6-cell dev set (choice/noul/score x en/vi)
    dev_samples: list[DecisionSample] = [
        _make_choice_sample("dev_c_en", group_id="dc1", state_lang="en", gold_id="a"),
        _make_choice_sample("dev_c_vi", group_id="dc2", state_lang="vi", gold_id="b"),
        _make_noul_sample("dev_n_en", group_id="dn1", state_lang="en", gold_id="true"),
        _make_noul_sample("dev_n_vi", group_id="dn2", state_lang="vi", gold_id="false"),
        _make_score_sample("dev_s_en", group_id="ds1", state_lang="en", gold_id="1"),
        _make_score_sample("dev_s_vi", group_id="ds2", state_lang="vi", gold_id="2"),
    ]

    out_dir = tmp_path / "run_out"

    # Run 1: stop right at the end of Phase 1 (max_steps_stop=2)
    res1 = run_pointer_training_loop(
        model=model,
        tokenizer=tokenizer,
        train_samples=train_samples,
        teacher_logp=teacher_logp,
        dev_samples=dev_samples,
        output_dir=out_dir,
        epochs=2,
        micro_batch_size=4,
        grad_accum_steps=1,
        eval_batch_size=4,
        eval_every_steps=2,
        phase1_steps_override=2,
        lr_head_p1=1e-3,
        lr_head_p2=3e-4,
        lr_backbone=5e-4,
        max_prompt_tokens=512,
        resume=False,
        seed=17,
        max_steps_stop=2,
    )
    assert res1["global_steps"] == 2
    assert (out_dir / "trainer_state.pt").is_file()
    assert (out_dir / "latest_model" / "pointer_config.json").is_file()
    assert (out_dir / "best_model" / "pointer_config.json").is_file()

    # Snapshot non-embedding backbone weights after Phase 1 (should be unchanged during Phase 1)
    backbone_after_p1 = {
        name: param.detach().clone()
        for name, param in model.backbone.named_parameters()
        if param is not model.get_embed_tokens().weight
    }

    # Run 2: resume from checkpoint and finish Phase 2
    res2 = run_pointer_training_loop(
        model=model,
        tokenizer=tokenizer,
        train_samples=train_samples,
        teacher_logp=teacher_logp,
        dev_samples=dev_samples,
        output_dir=out_dir,
        epochs=2,
        micro_batch_size=4,
        grad_accum_steps=1,
        eval_batch_size=4,
        eval_every_steps=2,
        phase1_steps_override=2,
        lr_head_p1=1e-3,
        lr_head_p2=3e-4,
        lr_backbone=5e-4,
        max_prompt_tokens=512,
        resume=True,
        seed=17,
        max_steps_stop=0,
    )
    assert res2["global_steps"] > 2
    assert (out_dir / "summary.json").is_file()

    # Verify base embed_tokens stayed bit-for-bit identical across both phases
    assert torch.equal(model.get_embed_tokens().weight.detach(), embed_before)

    # Verify non-embedding backbone params updated during Phase 2
    backbone_changed = any(
        not torch.equal(param.detach(), backbone_after_p1[name])
        for name, param in model.backbone.named_parameters()
        if name in backbone_after_p1
    )
    assert backbone_changed, "Expected non-embedding backbone parameters to update during Phase 2"

    # Verify best_model reloads cleanly via PieDecisionPointerModel.from_pretrained
    reloaded = PieDecisionPointerModel.from_pretrained(out_dir / "best_model")
    assert reloaded.config.architecture == "PieDecisionPointerModel"
    assert reloaded.config.hidden_size == 32


def test_load_pointer_weights_inplace_forwards_dtype_and_use_kernels_false(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    from scripts.train_pointer_v2 import _load_pointer_weights_inplace
    from transformers import AutoModel

    model = _tiny_pointer_model(hidden_size=32, vocab_size=128)
    model.backbone.to(dtype=torch.bfloat16)
    ckpt_dir = tmp_path / "ckpt_bf16"
    model.save_pretrained(ckpt_dir)

    orig_from_pretrained = AutoModel.from_pretrained
    seen_kwargs: list[dict[str, Any]] = []

    def _spy_from_pretrained(path: str, **kwargs: Any) -> Any:
        seen_kwargs.append(dict(kwargs))
        kwargs.pop("use_kernels", None)
        return orig_from_pretrained(path, **kwargs)

    monkeypatch.setattr(AutoModel, "from_pretrained", staticmethod(_spy_from_pretrained))
    _load_pointer_weights_inplace(model, ckpt_dir)
    assert seen_kwargs == [{"use_kernels": False, "dtype": torch.bfloat16}]

    fallback_kwargs: list[dict[str, Any]] = []

    def _spy_reject_use_kernels(path: str, **kwargs: Any) -> Any:
        fallback_kwargs.append(dict(kwargs))
        if "use_kernels" in kwargs:
            raise TypeError("unexpected keyword argument 'use_kernels'")
        return orig_from_pretrained(path, **kwargs)

    monkeypatch.setattr(AutoModel, "from_pretrained", staticmethod(_spy_reject_use_kernels))
    _load_pointer_weights_inplace(model, ckpt_dir)
    assert fallback_kwargs == [
        {"use_kernels": False, "dtype": torch.bfloat16},
        {"dtype": torch.bfloat16},
    ]


def test_train_pointer_v2_cli_defaults_v2_2() -> None:
    from scripts.train_pointer_v2 import parse_args

    args = parse_args(
        ["--train-jsonl", "train.jsonl", "--dev-jsonl", "dev.jsonl", "--output-dir", "out"]
    )
    assert args.base_model == "Qwen/Qwen3.5-2B"
    assert args.prompt_version == "p2-v1"
    assert args.bidirectional_full_attention is False
    assert args.detach_unsupervised_pair_anchor is True
    assert args.train_mode == "lora"
    assert args.epochs == 3
    assert args.lora_r == 32
    assert args.lora_alpha == 64
    assert args.micro_batch_size == 8
    assert args.grad_accum_steps == 8
    assert args.eval_batch_size == 24
    assert args.num_fusion_layers == 1
    assert args.layer_fusion_stride == 4
    assert args.cross_option_layers == 1
    assert args.cross_option_heads == 4
    assert args.cross_option_ffn_dim == 0
    assert args.cross_option_gate_init == 0.1
    assert args.lambda_pair == 0.35
    assert args.lambda_pair_tv == 0.0
    assert args.lambda_ptr_aux == 0.20
    assert args.lr_head_p2 == 3e-4
    assert args.phase2_warmup_ratio == 0.10
    assert args.gate_wrong_teacher is False
    assert args.gold_label_smoothing == 0.0
    assert args.max_micro_batch_tokens == 0

    args_off = parse_args(
        [
            "--train-jsonl",
            "train.jsonl",
            "--dev-jsonl",
            "dev.jsonl",
            "--output-dir",
            "out",
            "--bidirectional-full-attention",
            "--no-detach-unsupervised-pair-anchor",
            "--gate-wrong-teacher",
            "--gold-label-smoothing",
            "0.04",
            "--max-micro-batch-tokens",
            "8192",
        ]
    )
    assert args_off.bidirectional_full_attention is True
    assert args_off.detach_unsupervised_pair_anchor is False
    assert args_off.gate_wrong_teacher is True
    assert args_off.gold_label_smoothing == 0.04
    assert args_off.max_micro_batch_tokens == 8192


def test_plan_length_bucketed_paired_micro_batches_respects_token_cap() -> None:
    from scripts.train_pointer_v2 import plan_length_bucketed_paired_micro_batches

    # 16 short (~100 tokens) + 16 long (~1000 tokens), with coupled pairs
    sample_ids = [f"s_{i}" for i in range(32)]
    lengths = {f"s_{i}": (100 if i < 16 else 1000) for i in range(32)}
    pair_links = [(f"s_{2 * k}", f"s_{2 * k + 1}") for k in range(16)]

    mbs = plan_length_bucketed_paired_micro_batches(
        sample_ids,
        pair_links,
        lengths,
        micro_batch_size=8,
        max_micro_batch_tokens=4000,
        seed=17,
    )
    flat = [sid for mb in mbs for sid in mb]
    assert sorted(flat) == sorted(sample_ids)

    mb_of = {sid: idx for idx, mb in enumerate(mbs) for sid in mb}
    for a, b in pair_links:
        assert mb_of[a] == mb_of[b]

    short_mbs = [mb for mb in mbs if max(lengths[s] for s in mb) == 100]
    long_mbs = [mb for mb in mbs if max(lengths[s] for s in mb) == 1000]
    assert short_mbs and all(len(mb) == 8 for mb in short_mbs)
    assert long_mbs and all(len(mb) <= 4 for mb in long_mbs)
    assert all(len(mb) * max(lengths[s] for s in mb) <= 4000 for mb in mbs)


def test_plan_length_bucketed_paired_micro_batches_preserves_pairs_and_cuts_padding() -> None:
    from scripts.train_pointer_v2 import plan_length_bucketed_paired_micro_batches

    from piedecision.distill import plan_paired_micro_batches

    # 32 samples: 16 short (len ~100) and 16 long (len ~1000) with 8 coupled pairs
    sample_ids = [f"s_{i}" for i in range(32)]
    lengths = {f"s_{i}": (100 + i if i < 16 else 1000 + i) for i in range(32)}
    pair_links = [(f"s_{2 * k}", f"s_{2 * k + 1}") for k in range(8)]

    bucketed = plan_length_bucketed_paired_micro_batches(
        sample_ids,
        pair_links,
        lengths,
        micro_batch_size=8,
        seed=17,
    )
    flat = [sid for mb in bucketed for sid in mb]
    assert sorted(flat) == sorted(sample_ids)
    assert all(len(mb) <= 8 for mb in bucketed)

    # Every coupled pair must remain strictly inside the same micro-batch
    mb_of = {sid: idx for idx, mb in enumerate(bucketed) for sid in mb}
    for a, b in pair_links:
        assert mb_of[a] == mb_of[b]

    # Total padded tokens must be substantially lower than random paired batching
    random_mbs = plan_paired_micro_batches(sample_ids, pair_links, micro_batch_size=8, seed=17)
    padded_bucketed = sum(len(mb) * max(lengths[s] for s in mb) for mb in bucketed)
    padded_random = sum(len(mb) * max(lengths[s] for s in mb) for mb in random_mbs)
    assert padded_bucketed < padded_random * 0.80


def test_train_pointer_v2_2_hybrid_keeps_score_perms_and_trains_lm_plus_ptr(tmp_path: Path) -> None:
    from peft import LoraConfig, get_peft_model

    from piedecision.distill import resolve_lora_target_modules

    # Under p2-v2, score permutation_equivariant pairs are NOT dropped (letter codes permute!)
    score_samples = [
        _make_score_sample("sb"),
        _make_score_sample(
            "sp",
            metadata={"b2_pair": {"base_sample_id": "sb", "pair_kind": "permutation_equivariant"}},
        ),
    ]
    kept_v2, stats_v2 = filter_degenerate_pointer_samples(score_samples, prompt_version="p2-v2")
    assert len(kept_v2) == 2
    assert stats_v2["dropped_score_perm"] == 0

    torch.manual_seed(41)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    base_bb = Qwen2Model(cfg)
    plan = resolve_lora_target_modules(name for name, _ in base_bb.named_modules())
    peft_bb = get_peft_model(
        base_bb,
        LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=plan.target_leaf_names, bias="none"),
    )
    p_cfg = PieDecisionPointerConfig(
        prompt_version="p2-v2",
        base_model="tiny-qwen2-v22",
        hidden_size=32,
        proj_dim=16,
        residual_dim=16,
        max_prompt_tokens=512,
        train_mode="lora",
        cross_option_layers=1,
        cross_option_heads=4,
        cross_option_ffn_dim=32,
        cross_option_gate_init=0.1,
        use_lm_anchor=True,
    )
    model = PieDecisionPointerModel(backbone=peft_bb, config=p_cfg)
    model.head.set_letter_lm_weight(torch.randn(26, 32))

    tokenizer = _DummyTokenizer(vocab_size=128)
    train_samples = [
        _make_choice_sample(f"c_{i}", group_id=f"gc_{i}", gold_id="a") for i in range(4)
    ] + [
        _make_score_sample("sc_0", group_id="gsc_0", gold_id="2"),
        _make_score_sample(
            "sc_0_p",
            group_id="gsc_0",
            gold_id="2",
            metadata={"b2_pair": {"base_sample_id": "sc_0", "pair_kind": "permutation_equivariant"}},
        ),
        _make_noul_sample("n_0", group_id="gn_0", gold_id="true"),
        _make_noul_sample("n_1", group_id="gn_1", gold_id="false"),
    ]
    teacher_logp = {
        **{f"c_{i}": [float(np.log(0.7)), float(np.log(0.2)), float(np.log(0.1))] for i in range(4)},
        "sc_0": [float(np.log(0.1)), float(np.log(0.2)), float(np.log(0.7))],
        "n_0": [float(np.log(0.8)), float(np.log(0.2))],
        "n_1": [float(np.log(0.2)), float(np.log(0.8))],
    }
    dev_samples = [
        _make_choice_sample("dc_en", group_id="dc1", state_lang="en", gold_id="a"),
        _make_choice_sample("dc_vi", group_id="dc2", state_lang="vi", gold_id="b"),
        _make_noul_sample("dn_en", group_id="dn1", state_lang="en", gold_id="true"),
        _make_noul_sample("dn_vi", group_id="dn2", state_lang="vi", gold_id="false"),
        _make_score_sample("ds_en", group_id="ds1", state_lang="en", gold_id="1"),
        _make_score_sample("ds_vi", group_id="ds2", state_lang="vi", gold_id="2"),
    ]

    out_dir = tmp_path / "v22_run"
    merged_dir = tmp_path / "v22_merged"
    summary = run_pointer_training_loop(
        model=model,
        tokenizer=tokenizer,
        train_samples=train_samples,
        teacher_logp=teacher_logp,
        dev_samples=dev_samples,
        output_dir=out_dir,
        merge_bf16_dir=merged_dir,
        epochs=2,
        micro_batch_size=4,
        grad_accum_steps=1,
        eval_batch_size=4,
        eval_every_steps=2,
        phase1_steps_override=1,
        phase2_warmup_ratio=0.10,
        lambda_ptr_aux=0.20,
        lr_head_p1=1e-3,
        lr_head_p2=5e-4,
        lr_backbone=1e-4,
        max_prompt_tokens=512,
        seed=41,
    )
    assert summary["prompt_version"] == "p2-v2"
    assert summary["use_lm_anchor"] is True
    assert summary["filter_stats"]["dropped_score_perm"] == 0
    assert "lm_scale" in summary["head_diagnostics"]
    assert (merged_dir / "backbone").is_dir()

    reloaded = PieDecisionPointerModel.from_pretrained(merged_dir)
    assert reloaded.config.prompt_version == "p2-v2"
    assert reloaded.config.use_lm_anchor is True
    assert reloaded.head.letter_lm_weight is not None


def test_train_pointer_v2_gold_gating_custom_noul_irrelevant_and_monotonic(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    from scripts import train_pointer_v2 as tp

    model = _tiny_pointer_model(hidden_size=32, vocab_size=128)
    tokenizer = _DummyTokenizer(vocab_size=128)

    custom_noul_desc = {
        "true": "EXPLICIT_YES_MARKER_V2",
        "false": "EXPLICIT_NO_MARKER_V2",
    }
    captured_noul_descs: list[dict[str, str] | None] = []
    orig_render = tp.render_pointer_prompt

    def _spy_render(*args: Any, **kwargs: Any) -> Any:
        captured_noul_descs.append(kwargs.get("noul_descriptions"))
        return orig_render(*args, **kwargs)

    captured_loss_flags: list[tuple[bool, float]] = []
    orig_loss = tp.compute_pointer_b2_loss_torch

    def _spy_loss(*args: Any, **kwargs: Any) -> Any:
        captured_loss_flags.append(
            (bool(kwargs.get("gate_wrong_teacher")), float(kwargs.get("gold_label_smoothing", 0.0)))
        )
        return orig_loss(*args, **kwargs)

    monkeypatch.setattr(tp, "render_pointer_prompt", _spy_render)
    monkeypatch.setattr(tp, "compute_pointer_b2_loss_torch", _spy_loss)

    c_base = _make_choice_sample("cb0", group_id="g_ir", option_ids=["a", "b"], gold_id="a")
    c_irrel = _make_choice_sample(
        "cb0_ir",
        group_id="g_ir",
        option_ids=["a", "irrel", "b"],
        gold_id="a",
        metadata={
            "b2_pair": {
                "base_sample_id": "cb0",
                "pair_kind": "irrelevant_option",
                "keep_indices": [0, 2],
            }
        },
    )
    n_weak = _make_noul_sample(
        "nw0",
        group_id="g_mo",
        gold_id="true",
        metadata={"noul_descriptions": custom_noul_desc},
    )
    n_strong = _make_noul_sample(
        "ns0",
        group_id="g_mo",
        gold_id="false",
        metadata={
            "b2_pair": {
                "base_sample_id": "nw0",
                "pair_kind": "monotonic_geq",
            }
        },
    )
    # Wrong teacher on c_base (argmax="b" != gold="a") and teacher on n_weak
    teacher_logp = {
        "cb0": [float(np.log(0.1)), float(np.log(0.9))],
        "nw0": [float(np.log(0.8)), float(np.log(0.2))],
    }
    dev_samples = [
        _make_choice_sample("dc_en", group_id="dc1", state_lang="en", gold_id="a"),
        _make_choice_sample("dc_vi", group_id="dc2", state_lang="vi", gold_id="b"),
        _make_noul_sample("dn_en", group_id="dn1", state_lang="en", gold_id="true"),
        _make_noul_sample("dn_vi", group_id="dn2", state_lang="vi", gold_id="false"),
        _make_score_sample("ds_en", group_id="ds1", state_lang="en", gold_id="1"),
        _make_score_sample("ds_vi", group_id="ds2", state_lang="vi", gold_id="2"),
    ]

    summary = run_pointer_training_loop(
        model=model,
        tokenizer=tokenizer,
        train_samples=[c_base, c_irrel, n_weak, n_strong],
        teacher_logp=teacher_logp,
        dev_samples=dev_samples,
        output_dir=tmp_path / "gold_gated_run",
        epochs=1,
        micro_batch_size=4,
        grad_accum_steps=1,
        eval_batch_size=4,
        eval_every_steps=1,
        phase1_steps_override=1,
        gate_wrong_teacher=True,
        gold_label_smoothing=0.04,
        max_prompt_tokens=512,
        seed=53,
    )
    assert summary["gate_wrong_teacher"] is True
    assert summary["gold_label_smoothing"] == 0.04
    assert summary["global_steps"] == 1
    assert custom_noul_desc in captured_noul_descs
    assert captured_loss_flags
    assert all(flag == (True, 0.04) for flag in captured_loss_flags)


def test_train_pointer_v2_v2_1_lora_phase2_warmup_and_diagnostics(tmp_path: Path) -> None:
    from peft import LoraConfig, get_peft_model

    from piedecision.distill import resolve_lora_target_modules

    torch.manual_seed(29)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    base_bb = Qwen2Model(cfg)
    plan = resolve_lora_target_modules(name for name, _ in base_bb.named_modules())
    peft_bb = get_peft_model(
        base_bb,
        LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=plan.target_leaf_names, bias="none"),
    )
    p_cfg = PieDecisionPointerConfig(
        base_model="tiny-qwen2-v21",
        hidden_size=32,
        proj_dim=16,
        residual_dim=16,
        max_prompt_tokens=512,
        train_mode="lora",
        layer_fusion_indices=(0, 1),
        cross_option_layers=1,
        cross_option_heads=4,
        cross_option_ffn_dim=32,
    )
    model = PieDecisionPointerModel(backbone=peft_bb, config=p_cfg)

    # Verify Phase-2 warmup ratio=0.10 ramps linearly over 10 steps out of 100
    model.set_backbone_trainable(True)
    opt, sched = build_pointer_optimizer_and_scheduler(
        model,
        phase=2,
        lr_head=3e-4,
        lr_backbone=1e-4,
        weight_decay=0.01,
        total_phase_steps=100,
        warmup_ratio=0.10,
    )
    assert sched.get_last_lr()[0] == 0.0
    for _ in range(5):
        opt.step()
        sched.step()
    assert np.isclose(sched.get_last_lr()[0], 5e-5, rtol=1e-4)
    for _ in range(5):
        opt.step()
        sched.step()
    assert np.isclose(sched.get_last_lr()[0], 1e-4, rtol=1e-4)

    # Smoke end-to-end LoRA v2.1 loop with merged BF16 export + head_diagnostics
    tokenizer = _DummyTokenizer(vocab_size=128)
    train_samples = [
        _make_choice_sample(f"c_{i}", group_id=f"gc_{i}", gold_id="a") for i in range(4)
    ] + [
        _make_noul_sample(f"n_{i}", group_id=f"gn_{i}", gold_id="true") for i in range(4)
    ]
    teacher_logp = {
        **{f"c_{i}": [float(np.log(0.7)), float(np.log(0.2)), float(np.log(0.1))] for i in range(4)},
        **{f"n_{i}": [float(np.log(0.8)), float(np.log(0.2))] for i in range(4)},
    }
    dev_samples = [
        _make_choice_sample("dc_en", group_id="dc1", state_lang="en", gold_id="a"),
        _make_choice_sample("dc_vi", group_id="dc2", state_lang="vi", gold_id="b"),
        _make_noul_sample("dn_en", group_id="dn1", state_lang="en", gold_id="true"),
        _make_noul_sample("dn_vi", group_id="dn2", state_lang="vi", gold_id="false"),
        _make_score_sample("ds_en", group_id="ds1", state_lang="en", gold_id="1"),
        _make_score_sample("ds_vi", group_id="ds2", state_lang="vi", gold_id="2"),
    ]
    out_dir = tmp_path / "v21_run"
    merged_dir = tmp_path / "v21_merged"

    summary = run_pointer_training_loop(
        model=model,
        tokenizer=tokenizer,
        train_samples=train_samples,
        teacher_logp=teacher_logp,
        dev_samples=dev_samples,
        output_dir=out_dir,
        merge_bf16_dir=merged_dir,
        epochs=2,
        micro_batch_size=4,
        grad_accum_steps=1,
        eval_batch_size=4,
        eval_every_steps=2,
        phase1_steps_override=1,
        phase2_warmup_ratio=0.10,
        lr_head_p1=1e-3,
        lr_head_p2=3e-4,
        lr_backbone=1e-4,
        max_prompt_tokens=512,
        seed=29,
    )
    assert summary["layer_fusion_indices"] == [0, 1]
    assert summary["cross_option_layers"] == 1
    assert "layer_weights_q" in summary["head_diagnostics"]
    assert "layer_weights_k" in summary["head_diagnostics"]
    assert "cross_option_gates" in summary["head_diagnostics"]
    assert summary["history"]
    assert "head_diagnostics" in summary["history"][-1]
    assert (merged_dir / "backbone").is_dir()

    reloaded = PieDecisionPointerModel.from_pretrained(merged_dir)
    assert reloaded.config.train_mode == "full"
    assert reloaded.config.layer_fusion_indices == (0, 1)
    assert reloaded.config.cross_option_layers == 1


def test_train_pointer_v2_tpu_static_shapes_loop_and_cli_flags(tmp_path: Path) -> None:
    from scripts.train_pointer_v2 import parse_args

    args_tpu = parse_args(
        [
            "--train-jsonl",
            "train.jsonl",
            "--dev-jsonl",
            "dev.jsonl",
            "--output-dir",
            "out",
            "--device",
            "tpu",
            "--tpu-static-shapes",
            "--tpu-seq-buckets",
            "256,512,1024",
            "--tpu-k-buckets",
            "8",
            "--compile-model",
        ]
    )
    assert args_tpu.device == "tpu"
    assert args_tpu.tpu_static_shapes is True
    assert args_tpu.tpu_seq_buckets == "256,512,1024"
    assert args_tpu.tpu_k_buckets == "8"
    assert args_tpu.compile_model is True

    model = _tiny_pointer_model(hidden_size=32, vocab_size=128)
    tokenizer = _DummyTokenizer(vocab_size=128)
    seen_shapes: list[tuple[int, int, int]] = []
    orig_fwd = model.forward

    def _spy_fwd(*args: Any, **kwargs: Any) -> Any:
        seen_shapes.append(
            (
                int(kwargs["input_ids"].shape[0]),
                int(kwargs["input_ids"].shape[1]),
                int(kwargs["option_mask"].shape[1]),
            )
        )
        return orig_fwd(*args, **kwargs)

    model.forward = _spy_fwd  # type: ignore[method-assign]

    train_samples = [
        _make_choice_sample("tc0", group_id="g0", gold_id="a"),
        _make_noul_sample("tn0", group_id="g1", gold_id="true"),
        _make_score_sample("ts0", group_id="g2", gold_id="1"),
    ]
    dev_samples = [
        _make_choice_sample("dc_en", group_id="dc1", state_lang="en", gold_id="a"),
        _make_choice_sample("dc_vi", group_id="dc2", state_lang="vi", gold_id="b"),
        _make_noul_sample("dn_en", group_id="dn1", state_lang="en", gold_id="true"),
        _make_noul_sample("dn_vi", group_id="dn2", state_lang="vi", gold_id="false"),
        _make_score_sample("ds_en", group_id="ds1", state_lang="en", gold_id="1"),
        _make_score_sample("ds_vi", group_id="ds2", state_lang="vi", gold_id="2"),
    ]
    summary = run_pointer_training_loop(
        model=model,
        tokenizer=tokenizer,
        train_samples=train_samples,
        teacher_logp={},
        dev_samples=dev_samples,
        output_dir=tmp_path / "tpu_static_run",
        epochs=1,
        micro_batch_size=4,
        grad_accum_steps=1,
        eval_batch_size=4,
        eval_every_steps=1,
        phase1_steps_override=1,
        max_prompt_tokens=512,
        tpu_static_shapes=True,
        tpu_seq_buckets=(256, 512),
        tpu_k_buckets=(8,),
        seed=19,
    )
    assert summary["tpu_static_shapes"] is True
    assert summary["global_steps"] == 1
    assert seen_shapes
    # Every forward call (both train & eval) must stay strictly inside the static (4, {256,512}, 8) buckets!
    assert all(b == 4 and t in (256, 512) and k == 8 for b, t, k in seen_shapes), seen_shapes


def test_train_pointer_v2_3_p2_v3_probe_only_and_teacher_dropped_respected(tmp_path: Path) -> None:
    from dataclasses import replace

    model = _tiny_pointer_model(hidden_size=32, vocab_size=128)
    model.config = replace(model.config, prompt_version="p2-v3", use_lm_anchor=False)
    tokenizer = _DummyTokenizer(vocab_size=128)

    base_s = _make_score_sample(
        "s0",
        group_id="gs0",
        gold_id="2",
        metadata={"teacher_dropped": True},
    )
    probe_n = _make_noul_sample(
        "s0_probe",
        group_id="gs0",
        gold_id="true",
        metadata={
            "teacher_dropped": True,
            "b2_pair": {
                "base_sample_id": "s0",
                "pair_kind": "marginal_event",
                "event_mask": [False, False, True],
                "probe_only": True,
            },
        },
    )
    dev_samples = [
        _make_choice_sample("dc_en", group_id="dc1", state_lang="en", gold_id="a"),
        _make_choice_sample("dc_vi", group_id="dc2", state_lang="vi", gold_id="b"),
        _make_noul_sample("dn_en", group_id="dn1", state_lang="en", gold_id="true"),
        _make_noul_sample("dn_vi", group_id="dn2", state_lang="vi", gold_id="false"),
        _make_score_sample("ds_en", group_id="ds1", state_lang="en", gold_id="1"),
        _make_score_sample("ds_vi", group_id="ds2", state_lang="vi", gold_id="2"),
    ]
    summary = run_pointer_training_loop(
        model=model,
        tokenizer=tokenizer,
        train_samples=[base_s, probe_n],
        teacher_logp={
            "s0": [float(np.log(0.8)), float(np.log(0.1)), float(np.log(0.1))],
            "s0_probe": [float(np.log(0.9)), float(np.log(0.1))],
        },
        dev_samples=dev_samples,
        output_dir=tmp_path / "v23_run",
        epochs=1,
        micro_batch_size=4,
        grad_accum_steps=1,
        eval_batch_size=4,
        eval_every_steps=1,
        phase1_steps_override=1,
        lambda_pair=1.0,
        lambda_pair_tv=0.50,
        gold_label_smoothing=0.06,
        max_prompt_tokens=512,
        seed=31,
    )
    assert summary["prompt_version"] == "p2-v3"
    assert summary["lambda_pair"] == 1.0
    assert summary["lambda_pair_tv"] == 0.50
    assert summary["global_steps"] == 1


