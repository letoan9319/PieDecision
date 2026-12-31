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


def test_resolve_layer_fusion_indices() -> None:
    from piedecision.pointer_model import resolve_layer_fusion_indices

    assert resolve_layer_fusion_indices(24, 4, stride=4) == (11, 15, 19, 23)
    assert resolve_layer_fusion_indices(32, 4, stride=4) == (19, 23, 27, 31)
    assert resolve_layer_fusion_indices(24, 4, stride=2) == (17, 19, 21, 23)
    assert resolve_layer_fusion_indices(2, 4, stride=4) == (0, 1)
    assert resolve_layer_fusion_indices(6, 4, stride=4) == (2, 3, 4, 5)
    assert resolve_layer_fusion_indices(24, 1, stride=4) == (23,)


def test_pointer_head_v2_1_zero_init_cross_option_and_permutation_equivariance() -> None:
    torch.manual_seed(101)
    d, p, r, m = 32, 16, 16, 3
    head = PieDecisionPointerHead(
        hidden_size=d,
        proj_dim=p,
        residual_dim=r,
        num_fusion_layers=m,
        cross_option_layers=1,
        cross_option_heads=4,
        cross_option_ffn_dim=32,
    )

    assert len(head.layer_norms) == m
    assert head.layer_logits_q is not None and head.layer_logits_q.shape == (m,)
    assert head.layer_logits_k is not None and head.layer_logits_k.shape == (m,)
    assert len(head.cross_option_blocks) == 1
    blk = head.cross_option_blocks[0]
    assert float(blk.gate_attn.item()) == 0.0
    assert float(blk.gate_ffn.item()) == 0.0

    # Input: [B, M, D] for h_decide and [B, M, K, D] for h_options
    h_decide_layers = torch.randn(2, m, d, dtype=torch.bfloat16)
    h_options_layers = torch.randn(2, m, 3, d, dtype=torch.bfloat16)
    option_mask = torch.tensor([[True, True, True], [True, True, False]], dtype=torch.bool)

    # At init (zero-init residual_mlp + zero-init cross-option gates), logits match pure scaled dot of fused states
    logits_init = head(h_decide_layers, h_options_layers, option_mask)
    assert logits_init.dtype == torch.float32
    assert logits_init.shape == (2, 3)
    assert torch.isfinite(logits_init).all()
    assert float(logits_init[1, 2].item()) == pytest.approx(-1e9)

    with torch.no_grad():
        fused_d, fused_k = head.fuse_layers(h_decide_layers, h_options_layers)
        q = head.w_q(head.norm_q(fused_d))
        k = head.w_k(head.norm_k(fused_k))
        expected_dot = (k * q.unsqueeze(1)).sum(dim=-1) / math.sqrt(p)
        assert torch.allclose(logits_init[0], expected_dot[0], atol=1e-5)
        assert torch.allclose(logits_init[1, :2], expected_dot[1, :2], atol=1e-5)

    # Activate cross-option gates, role embeddings, and residual MLP
    with torch.no_grad():
        blk.gate_attn.fill_(0.5)
        blk.gate_ffn.fill_(0.3)
        blk.role_decide.fill_(0.1)
        blk.role_option.fill_(-0.1)
        head.residual_mlp[-1].weight.fill_(0.05)

        logits_active = head(h_decide_layers, h_options_layers, option_mask)

        # 1. Exact permutation equivariance over valid options
        perm = torch.tensor([2, 0, 1], dtype=torch.long)
        logits_perm = head(
            h_decide_layers[:1],
            h_options_layers[:1, :, perm, :],
            option_mask[:1, perm],
        )
        assert torch.allclose(logits_perm[0], logits_active[0, perm], atol=1e-5)

        # 2. Padded option slot values have ZERO influence on valid option logits
        h_opts_poisoned = h_options_layers.clone()
        h_opts_poisoned[1, :, 2, :] = 1e4
        logits_poisoned = head(h_decide_layers, h_opts_poisoned, option_mask)
        assert torch.allclose(logits_poisoned[1, :2], logits_active[1, :2], atol=1e-5)
        assert float(logits_poisoned[1, 2].item()) == pytest.approx(-1e9)

        # 3. Cross-option bidirectional interaction: perturbing option 1 affects option 0's logit!
        h_opts_mod = h_options_layers.clone()
        h_opts_mod[0, :, 1, :] += 5.0
        logits_mod = head(h_decide_layers, h_opts_mod, option_mask)
        assert not torch.allclose(logits_mod[0, 0], logits_active[0, 0], atol=1e-4)


def test_pointer_model_v2_1_multilayer_fusion_grad_checkpointing_lora_and_roundtrip(
    tmp_path: Path,
) -> None:
    torch.manual_seed(202)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    base_backbone = Qwen2Model(cfg)
    if hasattr(base_backbone, "activation_checkpointing_enable"):
        base_backbone.activation_checkpointing_enable()
    else:
        base_backbone.gradient_checkpointing_enable()

    plan = resolve_lora_target_modules(name for name, _ in base_backbone.named_modules())
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=plan.target_leaf_names,
        bias="none",
    )
    peft_backbone = get_peft_model(base_backbone, lora_cfg)

    p_cfg = PieDecisionPointerConfig(
        base_model="tiny-qwen2-4l",
        hidden_size=32,
        proj_dim=16,
        residual_dim=16,
        train_mode="lora",
        layer_fusion_indices=(0, 1, 2, 3),
        cross_option_layers=1,
        cross_option_heads=4,
        cross_option_ffn_dim=32,
    )
    model = PieDecisionPointerModel(backbone=peft_backbone, config=p_cfg)
    model.set_backbone_trainable(True)
    model.train()

    batch = _make_synthetic_batch(vocab_size=128)
    items = [
        PointerDistillBatchItem(sample_id="s0", k=3, teacher_logp_vocab=[-0.2, -2.0, -3.0], gold_index=0),
        PointerDistillBatchItem(sample_id="s1", k=2, teacher_logp_vocab=[-1.5, -0.3], gold_index=1),
    ]
    arrays = build_pointer_padded_arrays(items)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)

    # Run 2 steps so zero-init gates open on step 1 and full cross-option block gets grads on step 2
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        logits = model(**batch)
        loss_dict = compute_pointer_b2_loss_torch(
            logits,
            torch.from_numpy(arrays["mask"]),
            teacher_logp_vocab=torch.from_numpy(arrays["teacher_logp_vocab"]),
            has_teacher=torch.from_numpy(arrays["has_teacher"]),
            gold_indices=torch.from_numpy(arrays["gold_indices"]),
            is_score=torch.from_numpy(arrays["is_score"]),
        )
        loss_dict["loss"].backward()
        opt.step()

    # No leaked forward hooks on backbone decoder layers
    for layer in model.get_decoder_layers():
        assert len(layer._forward_hooks) == 0

    # embed_tokens frozen, while fusion logits, cross-option block, and layer-0 LoRA all updated/got grads
    assert model.get_embed_tokens().weight.requires_grad is False
    assert model.get_embed_tokens().weight.grad is None
    assert model.head.layer_logits_q is not None and model.head.layer_logits_q.grad is not None
    assert float(model.head.layer_logits_q.grad.abs().sum().item()) > 0.0
    assert model.head.layer_logits_k is not None and model.head.layer_logits_k.grad is not None
    assert float(model.head.layer_logits_k.grad.abs().sum().item()) > 0.0
    blk = model.head.cross_option_blocks[0]
    assert blk.gate_attn.grad is not None and float(blk.gate_attn.grad.abs().item()) > 0.0
    assert blk.qkv.weight.grad is not None and float(blk.qkv.weight.grad.abs().sum().item()) > 0.0
    layer0_lora_grads = [
        float(p.grad.abs().sum().item())
        for n, p in model.backbone.named_parameters()
        if "layers.0." in n and "lora_" in n and p.grad is not None
    ]
    assert layer0_lora_grads and sum(layer0_lora_grads) > 0.0

    # Merged save & reload preserves v2.1 config and matches logits
    model.eval()
    with torch.no_grad():
        live_logits = model(**batch)
    merged_dir = tmp_path / "ckpt_v2_1_merged"
    model.save_pretrained(merged_dir, merge_lora=True)
    reloaded = PieDecisionPointerModel.from_pretrained(merged_dir)
    reloaded.eval()
    assert reloaded.config.layer_fusion_indices == (0, 1, 2, 3)
    assert reloaded.config.cross_option_layers == 1
    assert reloaded.config.cross_option_heads == 4
    assert reloaded.config.cross_option_ffn_dim == 32
    with torch.no_grad():
        reloaded_logits = reloaded(**batch)
    assert torch.allclose(live_logits, reloaded_logits, atol=1e-4)


def test_pointer_model_legacy_v2_0_config_and_dtype_safety_and_unmerged_adapter_reload(
    tmp_path: Path,
) -> None:
    from transformers import Qwen2ForCausalLM

    # 1. Legacy v2.0 pointer_config.json without v2.1 keys parses cleanly with v2.0 defaults
    legacy_cfg = PieDecisionPointerConfig.from_dict(
        {
            "architecture": "PieDecisionPointerModel",
            "prompt_version": "p2-v1",
            "base_model": "Qwen/Qwen3.5-0.8B",
            "hidden_size": 32,
            "proj_dim": 16,
            "residual_dim": 16,
            "max_prompt_tokens": 16384,
            "temperature_cal": 1.0,
            "train_mode": "full",
        }
    )
    assert legacy_cfg.layer_fusion_indices == ()
    assert legacy_cfg.cross_option_layers == 0

    # 2. model.to(dtype=torch.bfloat16) keeps head in float32 while casting backbone to bfloat16
    torch.manual_seed(303)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    base_lm = Qwen2ForCausalLM(cfg)
    base_hf_dir = tmp_path / "local_base_hf"
    base_lm.save_pretrained(base_hf_dir)

    plan = resolve_lora_target_modules(name for name, _ in base_lm.model.named_modules())
    peft_bb = get_peft_model(
        base_lm.model,
        LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=plan.target_leaf_names, bias="none"),
    )
    v21_cfg = PieDecisionPointerConfig(
        base_model=str(base_hf_dir),
        hidden_size=32,
        proj_dim=16,
        residual_dim=16,
        train_mode="lora",
        layer_fusion_indices=(0, 1),
        cross_option_layers=1,
        cross_option_heads=4,
        cross_option_ffn_dim=32,
    )
    model = PieDecisionPointerModel(backbone=peft_bb, config=v21_cfg)
    with torch.no_grad():
        for name, param in model.backbone.named_parameters():
            if "lora_B" in name:
                param.fill_(0.05)
        model.head.cross_option_blocks[0].gate_attn.fill_(0.2)

    batch = _make_synthetic_batch(vocab_size=128)
    model.eval()

    # 2. Offline unmerged adapter/ save + from_pretrained reload round-trip (exact FP32 parity)
    with torch.no_grad():
        expected_fp32 = model(**batch)
    adapter_dir = tmp_path / "ckpt_v2_1_adapter"
    model.save_pretrained(adapter_dir, merge_lora=False)
    assert (adapter_dir / "adapter").is_dir()
    assert not (adapter_dir / "backbone").exists()

    reloaded_adapter = PieDecisionPointerModel.from_pretrained(adapter_dir)
    reloaded_adapter.eval()
    assert reloaded_adapter.config.train_mode == "lora"
    assert reloaded_adapter.config.layer_fusion_indices == (0, 1)
    with torch.no_grad():
        reloaded_fp32 = reloaded_adapter(**batch)
    assert torch.allclose(expected_fp32, reloaded_fp32, atol=1e-5)

    # 3. model.to(dtype=torch.bfloat16) keeps head in float32 while casting backbone to bfloat16
    model.to(dtype=torch.bfloat16)
    assert next(model.backbone.parameters()).dtype == torch.bfloat16
    assert all(p.dtype == torch.float32 for p in model.head.parameters())
    with torch.no_grad():
        bf16_logits = model(**batch)
    assert bf16_logits.dtype == torch.float32
    assert torch.isfinite(bf16_logits).all()


def test_v2_2_hybrid_lm_anchor_exact_causallm_parity_active_cross_opt_and_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from transformers import AutoTokenizer, Qwen2ForCausalLM

    from piedecision.pointer_prompts import (
        HYBRID_POINTER_PROMPT_VERSION,
        collate_pointer_batch,
        encode_pointer_prompt,
        render_pointer_prompt,
        render_systemone_pointer_prompt,
    )
    from piedecision.schema import ChoiceOption, ChoiceQuestion

    class _LetterStubTok:
        def __init__(self) -> None:
            self.pad_token_id = 0
            self.eos_token_id = 1
            self._letter_ids = {chr(ord("A") + i): 10 + i for i in range(26)}

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            if len(text) == 1 and text in self._letter_ids:
                return [self._letter_ids[text]]
            ids: list[int] = []
            for tok in text.split():
                if tok in self._letter_ids:
                    ids.append(self._letter_ids[tok])
                else:
                    ids.append(40 + (sum(ord(c) for c in tok) % 80))
            return ids

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            **kwargs: object,
        ) -> str:
            _ = (tokenize, add_generation_prompt, kwargs)
            return f"<|user|>\n {messages[0]['content']} <|assistant|>\n"

        def save_pretrained(self, path: str) -> None:
            Path(path).mkdir(parents=True, exist_ok=True)
            (Path(path) / "stub_tok.json").write_text("{}", encoding="utf-8")

    torch.manual_seed(404)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        tie_word_embeddings=False,
    )
    base_lm = Qwen2ForCausalLM(cfg)
    base_lm.eval()
    lm_dir = tmp_path / "tiny_causallm"
    base_lm.save_pretrained(lm_dir)

    stub_tok = _LetterStubTok()
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", classmethod(lambda cls, p: stub_tok))

    model, _tok = PieDecisionPointerModel.from_base_pretrained(
        str(lm_dir),
        train_mode="lora",
        lora_r=4,
        lora_alpha=8,
        proj_dim=16,
        residual_dim=16,
        prompt_version=HYBRID_POINTER_PROMPT_VERSION,
    )
    assert model.config.prompt_version == "p2-v2"
    assert model.config.use_lm_anchor is True
    assert model.config.layer_fusion_indices == ()
    assert model.config.cross_option_layers == 1
    assert model.config.cross_option_gate_init == pytest.approx(0.1)
    assert model.head.letter_lm_weight is not None
    assert model.head.letter_lm_weight.shape == (26, 32)
    assert model.head.letter_lm_weight.requires_grad is False

    # Build a 2-row batch: row 0 K=3 (has_lm_anchor=True, permuted), row 1 K=28 (has_lm_anchor=False fallback)
    q3 = ChoiceQuestion(
        type="choice",
        instructions="Pick team",
        options=[
            ChoiceOption(id="a", description="Alpha team"),
            ChoiceOption(id="b", description="Beta team"),
            ChoiceOption(id="c", description="Gamma team"),
        ],
    )
    p0 = render_pointer_prompt({"k": 1}, q3, permutation=1, seed=17, sample_id="s0", prompt_version="p2-v2")
    p1 = render_systemone_pointer_prompt(
        {"k": 2},
        {
            "type": "choice",
            "instructions": "Pick one of 28",
            "criteria": {f"o{i}": f"Option {i}" for i in range(28)},
        },
        prompt_version="p2-v2",
    )
    ex0 = encode_pointer_prompt(p0, stub_tok)
    ex1 = encode_pointer_prompt(p1, stub_tok)
    collated = collate_pointer_batch([ex0, ex1], pad_token_id=0)

    tensors = {
        "input_ids": torch.tensor(collated["input_ids"], dtype=torch.long),
        "attention_mask": torch.tensor(collated["attention_mask"], dtype=torch.long),
        "marker_types": torch.tensor(collated["marker_types"], dtype=torch.long),
        "opt_end_positions": torch.tensor(collated["opt_end_positions"], dtype=torch.long),
        "option_mask": torch.tensor(collated["option_mask"], dtype=torch.bool),
        "decide_positions": torch.tensor(collated["decide_positions"], dtype=torch.long),
        "option_code_indices": torch.tensor(collated["option_code_indices"], dtype=torch.long),
        "has_lm_anchor": torch.tensor(collated["has_lm_anchor"], dtype=torch.bool),
    }

    # 1. Exact zero-shot CausalLM parity on lm_logits component (at init LoRA B == 0)
    model.eval()
    with torch.no_grad():
        logits, ptr_logits, lm_logits = model(**tensors, return_components=True)
        assert lm_logits is not None

        # Row 0: compare lm_logits log_softmax vs raw Qwen2ForCausalLM logits at decide_position
        raw_out = base_lm(input_ids=torch.tensor([ex0.input_ids], dtype=torch.long)).logits[0, ex0.decide_position]
        expected_code_tids = [10 + idx for idx in ex0.option_code_indices]  # type: ignore[union-attr]
        raw_letter_logits = raw_out[expected_code_tids].float()
        assert torch.allclose(
            torch.log_softmax(lm_logits[0, :3], dim=-1),
            torch.log_softmax(raw_letter_logits, dim=-1),
            atol=1e-5,
        )

        # Row 1 (K=28 > 26): has_lm_anchor=False -> output logits equal pure ptr_logits exactly
        assert torch.allclose(logits[1, :28], ptr_logits[1, :28], atol=1e-6)

    # 2. Active CrossOptionBlock (gate_init=0.1) gets non-zero qkv/ffn/gate/lm_scale grads on STEP 1!
    model.set_backbone_trainable(True)
    model.train()
    logits_tr, ptr_tr, _ = model(**tensors, return_components=True)
    items = [
        PointerDistillBatchItem(sample_id="s0", k=3, teacher_logp_vocab=[-0.2, -2.0, -3.0], gold_index=0),
        PointerDistillBatchItem(sample_id="s1", k=28, teacher_logp_vocab=None, gold_index=5),
    ]
    arrs = build_pointer_padded_arrays(items, max_k=28)
    loss_main = compute_pointer_b2_loss_torch(
        logits_tr,
        torch.from_numpy(arrs["mask"]),
        teacher_logp_vocab=torch.from_numpy(arrs["teacher_logp_vocab"]),
        has_teacher=torch.from_numpy(arrs["has_teacher"]),
        gold_indices=torch.from_numpy(arrs["gold_indices"]),
    )["loss"]
    loss_aux = compute_pointer_b2_loss_torch(
        ptr_tr,
        torch.from_numpy(arrs["mask"]),
        teacher_logp_vocab=torch.from_numpy(arrs["teacher_logp_vocab"]),
        has_teacher=torch.from_numpy(arrs["has_teacher"]),
        gold_indices=torch.from_numpy(arrs["gold_indices"]),
    )["loss"]
    (loss_main + 0.2 * loss_aux).backward()

    blk = model.head.cross_option_blocks[0]
    assert blk.gate_attn.grad is not None and float(blk.gate_attn.grad.abs().item()) > 0.0
    assert blk.qkv.weight.grad is not None and float(blk.qkv.weight.grad.abs().sum().item()) > 0.0
    assert blk.ffn[0].weight.grad is not None and float(blk.ffn[0].weight.grad.abs().sum().item()) > 0.0
    assert model.head.log_lm_scale is not None and model.head.log_lm_scale.grad is not None
    assert float(model.head.log_lm_scale.grad.abs().item()) > 0.0

    # 3. Merged save & reload preserves letter_lm_weight, prompt_version="p2-v2", and exact logits
    model.eval()
    with torch.no_grad():
        for name, param in model.backbone.named_parameters():
            if "lora_B" in name:
                param.fill_(0.03)
        live_logits = model(**tensors)

    merged_dir = tmp_path / "ckpt_v2_2_merged"
    model.save_pretrained(merged_dir, tokenizer=stub_tok, merge_lora=True)
    reloaded = PieDecisionPointerModel.from_pretrained(merged_dir)
    reloaded.eval()
    assert reloaded.config.prompt_version == "p2-v2"
    assert reloaded.config.use_lm_anchor is True
    assert reloaded.head.letter_lm_weight is not None
    assert torch.allclose(reloaded.head.letter_lm_weight, model.head.letter_lm_weight, atol=1e-6)
    diag = reloaded.head.get_diagnostics()
    assert "lm_scale" in diag and "scale" in diag and "cross_option_gates" in diag
    with torch.no_grad():
        reloaded_logits = reloaded(**tensors)
    assert torch.allclose(live_logits, reloaded_logits, atol=1e-4)


def test_pointer_model_phase1_no_grad_and_phase2_non_reentrant_checkpointing() -> None:
    torch.manual_seed(123)
    backbone = _tiny_qwen2_backbone(hidden_size=32, vocab_size=128)
    plan = resolve_lora_target_modules(name for name, _ in backbone.named_modules())
    backbone.activation_checkpointing_enable(
        activation_checkpointing_kwargs={"use_reentrant": False}
    )
    peft_bb = get_peft_model(
        backbone,
        LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules=plan.target_leaf_names,
            bias="none",
        ),
    )
    config = PieDecisionPointerConfig(
        prompt_version="p2-v2",
        base_model="tiny-qwen2-p2v2-ckpt",
        hidden_size=32,
        proj_dim=16,
        residual_dim=16,
        train_mode="lora",
        cross_option_layers=1,
        cross_option_heads=4,
        cross_option_ffn_dim=32,
        cross_option_gate_init=0.1,
        use_lm_anchor=True,
    )
    model = PieDecisionPointerModel(backbone=peft_bb, config=config)
    model.head.set_letter_lm_weight(torch.randn(26, 32))

    # 1. Phase 1 under p2-v2 (has_markers=False): skips backbone autograd & zero .item() syncs
    model.set_backbone_trainable(False)
    model.train()
    batch_no_markers = _make_synthetic_batch(vocab_size=128)
    batch_no_markers["marker_types"] = torch.zeros_like(batch_no_markers["marker_types"])
    batch_no_markers["option_code_indices"] = torch.tensor([[0, 1, 2], [0, 1, 0]], dtype=torch.long)
    batch_no_markers["has_lm_anchor"] = torch.tensor([True, True], dtype=torch.bool)

    seen_grad_enabled: list[bool] = []
    seen_out_req_grad: list[bool] = []

    def _spy_backbone_hook(_mod: torch.nn.Module, _inp: object, output: object) -> None:
        seen_grad_enabled.append(torch.is_grad_enabled())
        hs = output[0] if isinstance(output, tuple) else getattr(output, "last_hidden_state", output)
        seen_out_req_grad.append(bool(hs.requires_grad))

    hook_handle = model.backbone.register_forward_hook(_spy_backbone_hook)
    try:
        logits_p1 = model(**batch_no_markers)
    finally:
        hook_handle.remove()

    assert seen_grad_enabled == [False]
    assert seen_out_req_grad == [False]
    loss_p1 = logits_p1[batch_no_markers["option_mask"]].pow(2).mean()
    loss_p1.backward()
    assert model.head.w_q.weight.grad is not None
    assert torch.isfinite(model.head.w_q.weight.grad).all()
    assert float(model.head.w_q.weight.grad.abs().sum().item()) > 0.0
    assert model.head.log_scale.grad is not None
    assert float(model.head.log_scale.grad.abs().item()) > 0.0
    assert model.head.log_lm_scale is not None and model.head.log_lm_scale.grad is not None
    assert float(model.head.log_lm_scale.grad.abs().item()) > 0.0

    # 2. Phase 1 under p2-v1 (has_markers=True): marker_embeddings still receives non-zero grads
    from dataclasses import replace

    model.zero_grad(set_to_none=True)
    model.config = replace(model.config, prompt_version="p2-v1")
    batch_markers = _make_synthetic_batch(vocab_size=128)
    batch_markers["option_code_indices"] = torch.tensor([[0, 1, 2], [0, 1, 0]], dtype=torch.long)
    batch_markers["has_lm_anchor"] = torch.tensor([True, True], dtype=torch.bool)
    logits_p1_m = model(**batch_markers)
    logits_p1_m[batch_markers["option_mask"]].pow(2).mean().backward()
    assert model.head.marker_embeddings.grad is not None
    assert torch.isfinite(model.head.marker_embeddings.grad).all()
    assert float(model.head.marker_embeddings.grad.abs().sum().item()) > 0.0

    # 3. Phase 2 under p2-v2 with non-reentrant activation checkpointing + frozen embed_tokens + PEFT LoRA
    model.config = replace(model.config, prompt_version="p2-v2")
    model.zero_grad(set_to_none=True)
    model.set_backbone_trainable(True)
    assert model.get_embed_tokens().weight.requires_grad is False
    logits_p2 = model(**batch_no_markers)
    logits_p2[batch_no_markers["option_mask"]].pow(2).mean().backward()

    lora_grads = [
        p.grad for n, p in model.backbone.named_parameters() if "lora_" in n and p.requires_grad
    ]
    assert lora_grads and all(g is not None and torch.isfinite(g).all() for g in lora_grads)
    assert any(float(g.abs().sum().item()) > 0.0 for g in lora_grads if g is not None)
    assert model.head.w_q.weight.grad is not None
    assert float(model.head.w_q.weight.grad.abs().sum().item()) > 0.0


def test_pointer_model_bidirectional_full_attention_unmasks_future_tokens_and_persists(
    tmp_path: Path,
) -> None:
    torch.manual_seed(42)
    bb_causal = _tiny_qwen2_backbone(hidden_size=32, vocab_size=128)
    bb_bidir = _tiny_qwen2_backbone(hidden_size=32, vocab_size=128)
    bb_bidir.load_state_dict(bb_causal.state_dict())

    cfg_causal = PieDecisionPointerConfig(
        prompt_version="p2-v4",
        base_model="tiny-qwen2",
        hidden_size=32,
        proj_dim=16,
        residual_dim=16,
        bidirectional_full_attention=False,
    )
    cfg_bidir = PieDecisionPointerConfig(
        prompt_version="p2-v4",
        base_model="tiny-qwen2",
        hidden_size=32,
        proj_dim=16,
        residual_dim=16,
        bidirectional_full_attention=True,
    )
    m_causal = PieDecisionPointerModel(backbone=bb_causal, config=cfg_causal).eval()
    m_bidir = PieDecisionPointerModel(backbone=bb_bidir, config=cfg_bidir).eval()
    assert m_bidir.backbone.config.is_causal is False

    ids_a = torch.tensor([[5, 11, 17, 23, 29, 31, 37, 41]], dtype=torch.long)
    ids_b = ids_a.clone()
    ids_b[0, 6] = 99  # mutate a future token after position 2
    attn_mask = torch.ones_like(ids_a)

    with torch.no_grad():
        hs_c_a = m_causal.backbone(input_ids=ids_a, attention_mask=attn_mask, use_cache=False).last_hidden_state
        hs_c_b = m_causal.backbone(input_ids=ids_b, attention_mask=attn_mask, use_cache=False).last_hidden_state
        hs_bi_a = m_bidir.backbone(input_ids=ids_a, attention_mask=attn_mask, use_cache=False).last_hidden_state
        hs_bi_b = m_bidir.backbone(input_ids=ids_b, attention_mask=attn_mask, use_cache=False).last_hidden_state

    # Causal backbone: token 2 cannot see future token 6 -> identical hidden state
    assert torch.allclose(hs_c_a[0, 2], hs_c_b[0, 2], atol=1e-6)
    # Bidirectional backbone: token 2 attends to future token 6 -> distinct hidden state
    assert not torch.allclose(hs_bi_a[0, 2], hs_bi_b[0, 2], atol=1e-5)

    # Save & reload must preserve bidirectional_full_attention=True and exact logits
    ckpt_dir = tmp_path / "ckpt_v24_bidir"
    m_bidir.save_pretrained(ckpt_dir)
    reloaded = PieDecisionPointerModel.from_pretrained(ckpt_dir).eval()
    assert reloaded.config.bidirectional_full_attention is True
    assert reloaded.backbone.config.is_causal is False
    batch = _make_synthetic_batch(vocab_size=128)
    batch["marker_types"] = torch.zeros_like(batch["marker_types"])
    with torch.no_grad():
        z1 = m_bidir(**batch)
        z2 = reloaded(**batch)
    assert torch.allclose(z1, z2, atol=1e-5)


def test_pointer_model_from_pretrained_resolves_hf_hub_repo_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import huggingface_hub

    torch.manual_seed(77)
    bb = _tiny_qwen2_backbone(hidden_size=32, vocab_size=128)
    cfg = PieDecisionPointerConfig(
        prompt_version="p2-v1",
        base_model="tiny-qwen2",
        hidden_size=32,
        proj_dim=16,
        residual_dim=16,
    )
    model = PieDecisionPointerModel(backbone=bb, config=cfg).eval()
    ckpt_dir = tmp_path / "hf_cached_snapshot"
    model.save_pretrained(ckpt_dir)

    seen_repos: list[str] = []

    def _fake_snapshot_download(*, repo_id: str, **kwargs: object) -> str:
        _ = kwargs
        seen_repos.append(repo_id)
        return str(ckpt_dir)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot_download)

    loaded = PieDecisionPointerModel.from_pretrained("letoan9319/PieDecision-2-2B").eval()
    assert seen_repos == ["letoan9319/PieDecision-2-2B"]
    batch = _make_synthetic_batch(vocab_size=128)
    with torch.no_grad():
        assert torch.allclose(model(**batch), loaded(**batch), atol=1e-5)


def test_pointer_model_forward_zero_item_sync_and_no_eval_param_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(101)
    bb = _tiny_qwen2_backbone(hidden_size=32, vocab_size=128)
    cfg = PieDecisionPointerConfig(
        prompt_version="p2-v1",
        base_model="tiny-qwen2",
        hidden_size=32,
        proj_dim=16,
        residual_dim=16,
    )
    model = PieDecisionPointerModel(backbone=bb, config=cfg).eval()
    batch_with_markers = _make_synthetic_batch(vocab_size=128)
    batch_no_markers = {
        **batch_with_markers,
        "marker_types": torch.zeros_like(batch_with_markers["marker_types"]),
    }

    # Reference logits before guarding .item()
    with torch.inference_mode():
        ref_with = model(**batch_with_markers).clone()
        ref_without = model(**batch_no_markers).clone()

    # Guard Tensor.item so any hidden GPU->CPU host sync during forward raises immediately
    def _forbid_item(self: torch.Tensor) -> object:
        raise AssertionError("Hidden tensor.item() host sync detected inside forward()!")

    param_scan_calls = 0
    orig_params = model.backbone.parameters

    def _spy_params(*args: object, **kwargs: object) -> object:
        nonlocal param_scan_calls
        param_scan_calls += 1
        return orig_params(*args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
    monkeypatch.setattr(model.backbone, "parameters", _spy_params)

    with torch.inference_mode():
        out_with = model(**batch_with_markers)
        out_without = model(**batch_no_markers)

    assert param_scan_calls == 0, "eval() forward must not scan backbone.parameters()"
    assert torch.allclose(out_with, ref_with, atol=1e-6)
    assert torch.allclose(out_without, ref_without, atol=1e-6)







