"""Tests for PieDecisionPointerHead and PieDecisionPointerModel (v2-Pointer)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen2Config, Qwen2Model

from piedecision.distill import resolve_lora_target_modules
from piedecision.pointer_loss import (
    PointerDistillBatchItem,
    build_pointer_padded_arrays,
    compute_pointer_b2_loss_torch,
)
from piedecision.pointer_model import (
    PieDecisionPointerConfig,
    PieDecisionPointerHead,
    PieDecisionPointerModel,
)
from piedecision.pointer_prompts import (
    MARKER_DECIDE,
    MARKER_NONE,
    MARKER_OPT_END,
    MARKER_OPT_START,
)


def _tiny_qwen2_backbone(hidden_size: int = 32, vocab_size: int = 128) -> Qwen2Model:
    cfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    return Qwen2Model(cfg)


def _make_synthetic_batch(
    *,
    vocab_size: int = 128,
) -> dict[str, torch.Tensor]:
    """Build a right-padded batch of 2 examples: K=3 (len 12) and K=2 (len 9)."""
    # Row 0: [tok, tok, OPT_START, tok, OPT_END(4), OPT_START, tok, OPT_END(7), OPT_START, tok, OPT_END(10), DECIDE(11)]
    # Row 1: [tok, OPT_START, tok, OPT_END(3), OPT_START, tok, OPT_END(6), DECIDE(7), pad(8)]
    input_ids = torch.tensor(
        [
            [5, 6, 1, 7, 2, 1, 8, 2, 1, 9, 2, 3],
            [10, 1, 11, 2, 1, 12, 2, 3, 0, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    attention_mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    marker_types = torch.tensor(
        [
            [
                MARKER_NONE,
                MARKER_NONE,
                MARKER_OPT_START,
                MARKER_NONE,
                MARKER_OPT_END,
                MARKER_OPT_START,
                MARKER_NONE,
                MARKER_OPT_END,
                MARKER_OPT_START,
                MARKER_NONE,
                MARKER_OPT_END,
                MARKER_DECIDE,
            ],
            [
                MARKER_NONE,
                MARKER_OPT_START,
                MARKER_NONE,
                MARKER_OPT_END,
                MARKER_OPT_START,
                MARKER_NONE,
                MARKER_OPT_END,
                MARKER_DECIDE,
                MARKER_NONE,
                MARKER_NONE,
                MARKER_NONE,
                MARKER_NONE,
            ],
        ],
        dtype=torch.long,
    )
    opt_end_positions = torch.tensor(
        [
            [4, 7, 10],
            [3, 6, 0],
        ],
        dtype=torch.long,
    )
    option_mask = torch.tensor(
        [
            [True, True, True],
            [True, True, False],
        ],
        dtype=torch.bool,
    )
    decide_positions = torch.tensor([11, 7], dtype=torch.long)
    return {
        "input_ids": input_ids % vocab_size,
        "attention_mask": attention_mask,
        "marker_types": marker_types,
        "opt_end_positions": opt_end_positions,
        "option_mask": option_mask,
        "decide_positions": decide_positions,
    }


def test_pointer_head_zero_init_residual_and_param_count() -> None:
    torch.manual_seed(0)
    d, p, r = 1024, 256, 256
    head = PieDecisionPointerHead(hidden_size=d, proj_dim=p, residual_dim=r)

    # Final linear layer of residual_mlp must be strictly zero-initialized
    final_linear = head.residual_mlp[-1]
    assert isinstance(final_linear, torch.nn.Linear)
    assert torch.equal(final_linear.weight, torch.zeros_like(final_linear.weight))
    assert final_linear.bias is not None
    assert torch.equal(final_linear.bias, torch.zeros_like(final_linear.bias))
    assert float(head.log_scale.item()) == 0.0
    assert head.marker_embeddings.shape == (3, d)

    # Exact parameter count:
    # norm_q (D) + norm_k (D) + w_q (D*P) + w_k (D*P) + residual_mlp (P*R + R + R*1 + 1)
    # + log_scale (1) + marker_embeddings (3*D)
    expected_params = 2 * d + 2 * d * p + (p * r + r + r + 1) + 1 + 3 * d
    actual_params = sum(param.numel() for param in head.parameters())
    assert actual_params == expected_params

    # Forward casts bf16 -> fp32, masks invalid options to -1e9, and matches pure scaled dot at init
    h_decide = torch.randn(2, d, dtype=torch.bfloat16)
    h_options = torch.randn(2, 3, d, dtype=torch.bfloat16)
    option_mask = torch.tensor([[True, True, True], [True, False, False]], dtype=torch.bool)

    logits = head(h_decide, h_options, option_mask)
    assert logits.dtype == torch.float32
    assert logits.shape == (2, 3)
    assert float(logits[1, 1].item()) == pytest.approx(-1e9)
    assert float(logits[1, 2].item()) == pytest.approx(-1e9)

    with torch.no_grad():
        q = head.w_q(head.norm_q(h_decide.float()))
        k = head.w_k(head.norm_k(h_options.float()))
        expected_dot = (k * q.unsqueeze(1)).sum(dim=-1) / math.sqrt(p)
        assert torch.allclose(logits[0], expected_dot[0], atol=1e-5)
        assert torch.allclose(logits[1, 0], expected_dot[1, 0], atol=1e-5)

    # init_markers_from_embeddings with stub tokenizer (including empty-id fallback)
    embed = torch.nn.Embedding(32, d)

    class _StubTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            if text == "<option>":
                return [1, 2]
            if text == "</option>":
                return [3]
            return []  # trigger fallback for "Decision:"

    head.init_markers_from_embeddings(embed, _StubTok())
    expected_m0 = embed.weight[[1, 2]].float().mean(dim=0)
    expected_m1 = embed.weight[[3]].float().mean(dim=0)
    assert torch.allclose(head.marker_embeddings[0], expected_m0, atol=1e-6)
    assert torch.allclose(head.marker_embeddings[1], expected_m1, atol=1e-6)
    assert torch.isfinite(head.marker_embeddings[2]).all()


def test_pointer_model_inputs_embeds_marker_injection_and_no_lm_head() -> None:
    torch.manual_seed(42)
    backbone = _tiny_qwen2_backbone(hidden_size=32, vocab_size=128)
    config = PieDecisionPointerConfig(
        base_model="tiny-qwen2",
        hidden_size=32,
        proj_dim=16,
        residual_dim=16,
        train_mode="full",
    )
    model = PieDecisionPointerModel(backbone=backbone, config=config)
    model.eval()

    assert not hasattr(model, "lm_head")
    assert model.get_embed_tokens().weight.requires_grad is False

    batch = _make_synthetic_batch(vocab_size=128)
    with torch.no_grad():
        logits_base = model(**batch)
    assert logits_base.shape == (2, 3)
    assert logits_base.dtype == torch.float32
    assert torch.isfinite(logits_base[batch["option_mask"]]).all()
    assert float(logits_base[1, 2].item()) == pytest.approx(-1e9)

    # Changing input_ids at marker positions must NOT change outputs (markers overwrite via inputs_embeds)
    batch_alt_ids = {k: v.clone() for k, v in batch.items()}
    marker_pos_mask = batch_alt_ids["marker_types"] > 0
    batch_alt_ids["input_ids"][marker_pos_mask] = 99
    with torch.no_grad():
        logits_alt_ids = model(**batch_alt_ids)
    assert torch.allclose(logits_base, logits_alt_ids, atol=1e-6)

    # Changing head.marker_embeddings MUST change outputs
    with torch.no_grad():
        model.head.marker_embeddings.add_(0.5)
        logits_shifted = model(**batch)
    assert not torch.allclose(logits_base, logits_shifted, atol=1e-5)


def test_pointer_model_frozen_vocab_grad_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(7)
    backbone = _tiny_qwen2_backbone(hidden_size=32, vocab_size=128)
    config = PieDecisionPointerConfig(
        base_model="tiny-qwen2",
        hidden_size=32,
        proj_dim=16,
        residual_dim=16,
        train_mode="full",
    )
    model = PieDecisionPointerModel(backbone=backbone, config=config)
    model.train()

    batch = _make_synthetic_batch(vocab_size=128)
    logits = model(**batch)

    items = [
        PointerDistillBatchItem(
            sample_id="s0",
            k=3,
            teacher_logp_vocab=[-0.2, -2.0, -3.0],
            gold_index=0,
        ),
        PointerDistillBatchItem(
            sample_id="s1",
            k=2,
            teacher_logp_vocab=[-1.5, -0.3],
            gold_index=1,
        ),
    ]
    arrays = build_pointer_padded_arrays(items)
    loss_dict = compute_pointer_b2_loss_torch(
        logits,
        torch.from_numpy(arrays["mask"]),
        teacher_logp_vocab=torch.from_numpy(arrays["teacher_logp_vocab"]),
        has_teacher=torch.from_numpy(arrays["has_teacher"]),
        gold_indices=torch.from_numpy(arrays["gold_indices"]),
        is_score=torch.from_numpy(arrays["is_score"]),
    )
    loss_dict["loss"].backward()

    # embed_tokens must stay frozen (no grad), while marker_embeddings and head get grads
    assert model.get_embed_tokens().weight.requires_grad is False
    assert model.get_embed_tokens().weight.grad is None
    assert model.head.marker_embeddings.grad is not None
    assert float(model.head.marker_embeddings.grad.abs().sum().item()) > 0.0
    assert model.head.w_q.weight.grad is not None

    # set_backbone_trainable toggles non-embedding backbone params while keeping embed frozen & head trainable
    model.set_backbone_trainable(False)
    assert model.get_embed_tokens().weight.requires_grad is False
    assert all(p.requires_grad for p in model.head.parameters())
    embed_param = model.get_embed_tokens().weight
    non_embed_backbone = [p for p in model.backbone.parameters() if p is not embed_param]
    assert non_embed_backbone
    assert all(not p.requires_grad for p in non_embed_backbone)

    model.set_backbone_trainable(True)
    assert model.get_embed_tokens().weight.requires_grad is False
    assert all(p.requires_grad for p in model.head.parameters())
    assert all(p.requires_grad for p in non_embed_backbone)

    # Save & reload full checkpoint
    ckpt_dir = tmp_path / "ckpt_full"
    model.eval()
    with torch.no_grad():
        expected_logits = model(**batch)

    model.save_pretrained(ckpt_dir)
    assert (ckpt_dir / "pointer_config.json").is_file()
    assert (ckpt_dir / "pointer_head.safetensors").is_file()
    assert (ckpt_dir / "backbone").is_dir()

    reloaded = PieDecisionPointerModel.from_pretrained(ckpt_dir)
    reloaded.eval()
    assert reloaded.config == model.config
    assert reloaded.get_embed_tokens().weight.requires_grad is False
    with torch.no_grad():
        reloaded_logits = reloaded(**batch)
    assert torch.allclose(expected_logits, reloaded_logits, atol=1e-5)


def test_pointer_model_lora_save_and_merge_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(11)
    base_backbone = _tiny_qwen2_backbone(hidden_size=32, vocab_size=128)
    plan = resolve_lora_target_modules(name for name, _ in base_backbone.named_modules())
    assert plan.target_leaf_names

    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=plan.target_leaf_names,
        bias="none",
    )
    peft_backbone = get_peft_model(base_backbone, lora_cfg)

    config = PieDecisionPointerConfig(
        base_model="tiny-qwen2",
        hidden_size=32,
        proj_dim=16,
        residual_dim=16,
        train_mode="lora",
    )
    model = PieDecisionPointerModel(backbone=peft_backbone, config=config)

    # Perturb LoRA B weights so adapter produces a non-trivial delta
    with torch.no_grad():
        for name, param in model.backbone.named_parameters():
            if "lora_B" in name:
                param.fill_(0.05)

    model.eval()
    batch = _make_synthetic_batch(vocab_size=128)
    with torch.no_grad():
        lora_logits = model(**batch)

    # 1. Save unmerged adapter
    unmerged_dir = tmp_path / "ckpt_lora_adapter"
    model.save_pretrained(unmerged_dir, merge_lora=False)
    assert (unmerged_dir / "pointer_config.json").is_file()
    assert (unmerged_dir / "pointer_head.safetensors").is_file()
    assert (unmerged_dir / "adapter").is_dir()
    assert not (unmerged_dir / "backbone").exists()

    # 2. Save merged backbone (must be non-destructive to live PEFT model)
    merged_dir = tmp_path / "ckpt_lora_merged"
    model.save_pretrained(merged_dir, merge_lora=True)
    assert (merged_dir / "pointer_config.json").is_file()
    assert (merged_dir / "pointer_head.safetensors").is_file()
    assert (merged_dir / "backbone").is_dir()
    assert not (merged_dir / "adapter").exists()

    saved_cfg = json.loads((merged_dir / "pointer_config.json").read_text(encoding="utf-8"))
    assert saved_cfg["train_mode"] == "full"

    # Live model must still be intact and produce identical logits
    with torch.no_grad():
        live_after_merge_logits = model(**batch)
    assert torch.allclose(lora_logits, live_after_merge_logits, atol=1e-5)

    # Reloaded merged model must match live LoRA model logits
    reloaded_merged = PieDecisionPointerModel.from_pretrained(merged_dir)
    reloaded_merged.eval()
    with torch.no_grad():
        merged_logits = reloaded_merged(**batch)
    assert torch.allclose(lora_logits, merged_logits, atol=1e-4)


def test_pointer_model_aligns_head_device_and_fp32_dtype(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(19)
    backbone = _tiny_qwen2_backbone(hidden_size=32, vocab_size=128).to(dtype=torch.bfloat16)
    config = PieDecisionPointerConfig(
        base_model="tiny-qwen2",
        hidden_size=32,
        proj_dim=16,
        residual_dim=16,
        train_mode="full",
    )
    head = PieDecisionPointerHead(hidden_size=32, proj_dim=16, residual_dim=16).to(
        dtype=torch.bfloat16
    )

    model = PieDecisionPointerModel(backbone=backbone, config=config, head=head)
    expected_device = next(model.backbone.parameters()).device
    for param in model.head.parameters():
        assert param.device == expected_device
        assert param.dtype == torch.float32

    ckpt_dir = tmp_path / "ckpt_device_align"
    model.save_pretrained(ckpt_dir)

    to_calls: list[tuple[torch.device | None, torch.dtype | None]] = []
    orig_to = PieDecisionPointerHead.to

    def _spy_to(self: PieDecisionPointerHead, *args: object, **kwargs: object) -> PieDecisionPointerHead:
        to_calls.append((kwargs.get("device"), kwargs.get("dtype")))  # type: ignore[arg-type]
        return orig_to(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(PieDecisionPointerHead, "to", _spy_to)
    reloaded = PieDecisionPointerModel.from_pretrained(ckpt_dir)

    reloaded_device = next(reloaded.backbone.parameters()).device
    assert (reloaded_device, torch.float32) in to_calls
    for param in reloaded.head.parameters():
        assert param.device == reloaded_device
        assert param.dtype == torch.float32


def test_pointer_model_from_pretrained_use_kernels_false_and_typeerror_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from transformers import AutoModel

    torch.manual_seed(23)
    backbone = _tiny_qwen2_backbone(hidden_size=32, vocab_size=128)
    config = PieDecisionPointerConfig(
        base_model="tiny-qwen2",
        hidden_size=32,
        proj_dim=16,
        residual_dim=16,
        train_mode="full",
    )
    model = PieDecisionPointerModel(backbone=backbone, config=config)
    ckpt_dir = tmp_path / "ckpt_use_kernels"
    model.save_pretrained(ckpt_dir)

    orig_from_pretrained = AutoModel.from_pretrained
    seen_kwargs: list[dict[str, object]] = []

    def _spy_accept_use_kernels(path: str, **kwargs: object) -> object:
        seen_kwargs.append(dict(kwargs))
        kwargs.pop("use_kernels", None)
        return orig_from_pretrained(path, **kwargs)

    monkeypatch.setattr(AutoModel, "from_pretrained", staticmethod(_spy_accept_use_kernels))
    PieDecisionPointerModel.from_pretrained(ckpt_dir)
    assert seen_kwargs == [{"use_kernels": False}]

    fallback_calls: list[dict[str, object]] = []

    def _spy_reject_use_kernels(path: str, **kwargs: object) -> object:
        fallback_calls.append(dict(kwargs))
        if "use_kernels" in kwargs:
            raise TypeError("unexpected keyword argument 'use_kernels'")
        return orig_from_pretrained(path, **kwargs)

    monkeypatch.setattr(AutoModel, "from_pretrained", staticmethod(_spy_reject_use_kernels))
    reloaded = PieDecisionPointerModel.from_pretrained(ckpt_dir)
    assert fallback_calls == [{"use_kernels": False}, {}]
    assert reloaded.config == config

