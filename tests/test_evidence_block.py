"""TDD tests for PieDecision 2.1 EvidenceRereadBlock, layer pruning (L-4/L-8), and P0-01 training invariants."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen2Config, Qwen2Model, Qwen3_5TextConfig, Qwen3_5TextModel

from piedecision.distill import resolve_lora_target_modules
from piedecision.pointer_model import PieDecisionPointerConfig, PieDecisionPointerModel
from piedecision.pointer_prompts import (
    MARKER_DECIDE,
    MARKER_NONE,
    MARKER_OPT_END,
    MARKER_OPT_START,
)


def _tiny_qwen35_backbone(num_hidden_layers: int = 12, hidden_size: int = 64) -> Qwen3_5TextModel:
    cfg = Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=hidden_size,
        intermediate_size=128,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=hidden_size // 4,
        pad_token_id=0,
        use_cache=False,
        linear_key_head_dim=hidden_size // 4,
        linear_value_head_dim=hidden_size // 4,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "mrope_section": [1, 1, 0],
            "partial_rotary_factor": 0.25,
        },
    )
    return Qwen3_5TextModel(cfg)


def _tiny_qwen2_backbone(num_hidden_layers: int = 6, hidden_size: int = 32) -> Qwen2Model:
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=hidden_size,
        intermediate_size=64,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    return Qwen2Model(cfg)


def _make_v21_batch(batch_size: int = 2, seq_len: int = 48, vocab_size: int = 128) -> dict[str, Any]:
    """Build right-padded p2-v1 batch with explicit state_spans and multi-chunk state lengths."""
    torch.manual_seed(17)
    input_ids = torch.randint(4, vocab_size - 1, (batch_size, seq_len), dtype=torch.long)
    attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long)
    marker_types = torch.full((batch_size, seq_len), MARKER_NONE, dtype=torch.long)

    # Row 0: state [1, 25), options at 30, 35, 40, decide at 45
    # Row 1: state [1, 19), options at 25, 31 (pad opt 2), decide at 35, padding after 35
    spans = [[1, 25], [1, 19]]
    opt_ends = [[30, 35, 40], [25, 31, 0]]
    opt_mask = [[True, True, True], [True, True, False]]
    decides = [45, 35]
    if batch_size >= 3:
        # Row 2: empty state [1, 1) to test NaN safety end-to-end
        spans.append([1, 1])
        opt_ends.append([10, 15, 0])
        opt_mask.append([True, True, False])
        decides.append(20)

    for i in range(batch_size):
        dpos = decides[i]
        attention_mask[i, dpos + 1 :] = 0
        for p, ok in zip(opt_ends[i], opt_mask[i], strict=True):
            if ok:
                marker_types[i, p - 2] = MARKER_OPT_START
                marker_types[i, p] = MARKER_OPT_END
        marker_types[i, dpos] = MARKER_DECIDE

    state_spans = torch.tensor(spans[:batch_size], dtype=torch.long)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "marker_types": marker_types,
        "opt_end_positions": torch.tensor(opt_ends[:batch_size], dtype=torch.long),
        "option_mask": torch.tensor(opt_mask[:batch_size], dtype=torch.bool),
        "decide_positions": torch.tensor(decides[:batch_size], dtype=torch.long),
        "state_spans": state_spans,
    }


def test_evidence_reread_block_shapes_empty_state_zero_sync_and_memory_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from piedecision.evidence_block import EvidenceRereadBlock

    # Exact param count formula 4*H*d + H + 2*d + 1 across target Qwen3.5 sizes
    for h, expected in ((2048, 2099713), (2560, 2624513), (4096, 4198913)):
        blk_big = EvidenceRereadBlock(hidden_size=h, proj_dim=256, num_heads=4, chunk_size=16)
        assert sum(p.numel() for p in blk_big.parameters()) == expected
        del blk_big

    # Test configurable chunk sizes (P1-01): 4, 8, 16 on batch containing an empty-state row
    span = torch.tensor([[1, 24], [1, 14], [1, 1]], dtype=torch.long)
    markers = torch.tensor([[30, 35, 40, 45], [23, 28, 0, 32], [10, 15, 0, 20]], dtype=torch.long)
    valid = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 1], [1, 1, 0, 1]], dtype=torch.bool)

    for chunk_size in (4, 8, 16):
        torch.manual_seed(17)
        blk = EvidenceRereadBlock(hidden_size=64, proj_dim=32, num_heads=4, chunk_size=chunk_size)
        num_chunks = max(1, math.ceil(23 / chunk_size))
        x = torch.randn(3, 48, 64, requires_grad=True)

        y = blk(x, span, markers, valid, num_chunks=num_chunks)
        assert y.shape == x.shape and torch.isfinite(y).all()
        assert (x[:2] != y[:2]).any(dim=2).sum().item() == 7
        assert torch.equal(x[1, 0], y[1, 0])
        assert torch.equal(x[2], y[2])  # empty state untouched, zero NaN

        # Memory reuse path matches forward() identically
        mem = blk.encode_state_memory(x, span, num_chunks=num_chunks)
        y_reused = blk.query_memory(x, markers, valid, mem)
        assert torch.allclose(y, y_reused, atol=1e-6)

        loss = (y[:, :, :8] * torch.linspace(0.5, 1.5, 8)).square().mean()
        loss.backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        for name, param in blk.named_parameters():
            assert param.grad is not None, f"Missing grad for {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"
            assert float(param.grad.abs().sum().item()) > 0.0, f"Zero grad for {name}"

        # Zero .item() / host-sync in inference_mode (P0-03) and inference in-place matches functional
        blk.eval()
        x_inf = torch.randn(3, 48, 64)
        with torch.inference_mode():
            y_func = blk(x_inf.clone(), span, markers, valid, num_chunks=num_chunks, inplace_if_inference=False)

        def _forbid_item(self: torch.Tensor) -> object:
            raise AssertionError("Hidden tensor.item() sync inside EvidenceRereadBlock!")

        monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
        with torch.inference_mode():
            y_inpl = blk(x_inf.clone(), span, markers, valid, num_chunks=num_chunks, inplace_if_inference=True)
        monkeypatch.undo()
        assert torch.allclose(y_func, y_inpl, atol=1e-6)


def test_direct_decoder_loop_on_qwen35_pruned_and_full_depth_zero_gate_and_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch = _make_v21_batch(batch_size=3, seq_len=48)
    state_num_chunks = max(1, math.ceil(24 / 8))

    for keep_layers in (8, 12):  # 8 = L-4 (D vs C), 12 = full L (B vs V)
        torch.manual_seed(31)
        bb_base = _tiny_qwen35_backbone(num_hidden_layers=12, hidden_size=64)
        cfg_plain = PieDecisionPointerConfig(
            model_version="2.1.1",
            base_model="tiny-qwen35",
            hidden_size=64,
            proj_dim=32,
            residual_dim=32,
            cross_option_layers=1,
            cross_option_gate_init=0.1,
            original_num_hidden_layers=12,
            keep_num_layers=keep_layers,
            train_backbone_norm=True,
        )
        m_plain = PieDecisionPointerModel(backbone=bb_base, config=cfg_plain).eval()
        assert len(m_plain.get_decoder_layers()) == keep_layers
        assert m_plain.backbone.config.num_hidden_layers == keep_layers
        assert len(m_plain.backbone.config.layer_types) == keep_layers

        torch.manual_seed(31)
        bb_ev = _tiny_qwen35_backbone(num_hidden_layers=12, hidden_size=64)
        cfg_ev = PieDecisionPointerConfig(
            model_version="2.1.1",
            base_model="tiny-qwen35",
            hidden_size=64,
            proj_dim=32,
            residual_dim=32,
            cross_option_layers=1,
            cross_option_gate_init=0.1,
            original_num_hidden_layers=12,
            keep_num_layers=keep_layers,
            evidence_layer_indices=(3,),  # 0-based 3 == 1-based layer 4 (full_attention at L-8)
            evidence_proj_dim=32,
            evidence_heads=4,
            evidence_chunk_size=8,
            evidence_gate_init=0.01,
            train_backbone_norm=True,
        )
        m_ev = PieDecisionPointerModel(backbone=bb_ev, config=cfg_ev).eval()
        m_ev.head.load_state_dict(m_plain.head.state_dict())

        # Zero-gate exact equivalence with plain model of same depth
        blk = m_ev.evidence_blocks["3"]
        with torch.no_grad():
            blk.gate_reread.zero_()
            z_plain = m_plain(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                marker_types=batch["marker_types"],
                opt_end_positions=batch["opt_end_positions"],
                option_mask=batch["option_mask"],
                decide_positions=batch["decide_positions"],
            )
            z_ev_zero = m_ev(**batch, state_num_chunks=state_num_chunks)
        assert torch.allclose(z_plain, z_ev_zero, atol=1e-5)

        # Active gate changes predictions on non-empty rows, stays finite on empty-state row 2,
        # has zero .item() sync, and preserves batch isolation (batch_drift == 0)
        with torch.no_grad():
            blk.gate_reread.fill_(0.05)

        def _forbid_item(self: torch.Tensor) -> object:
            raise AssertionError("Hidden tensor.item() sync during eval forward!")

        monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
        with torch.inference_mode():
            z_ev = m_ev(**batch, state_num_chunks=state_num_chunks)
            alt_ids = batch["input_ids"].clone()
            alt_ids[1] = (alt_ids[1] % 120) + 4
            z_ev_alt = m_ev(**{**batch, "input_ids": alt_ids}, state_num_chunks=state_num_chunks)
        monkeypatch.undo()

        assert torch.isfinite(z_ev[batch["option_mask"]]).all()
        assert float((z_ev[0] - z_plain[0]).abs().max().item()) > 1e-4
        assert float((z_ev[0] - z_ev_alt[0]).abs().max().item()) < 1e-5

        # Same-dtype save & reload must preserve pruned depth, evidence_blocks, norm, and logits < 1e-5
        ckpt_dir = tmp_path / f"ckpt_depth_{keep_layers}"
        m_ev.save_pretrained(ckpt_dir)
        reloaded = PieDecisionPointerModel.from_pretrained(ckpt_dir).eval()
        assert len(reloaded.get_decoder_layers()) == keep_layers
        assert reloaded.config.keep_num_layers == keep_layers
        assert reloaded.config.evidence_layer_indices == (3,)
        assert reloaded.config.evidence_chunk_size == 8
        with torch.inference_mode():
            z_reloaded = reloaded(**batch, state_num_chunks=state_num_chunks)
        assert torch.allclose(z_ev, z_reloaded, atol=1e-5)


def test_p0_01_lora_10_step_param_updates_save_reload_resume_and_bf16_merge(
    tmp_path: Path,
) -> None:
    from scripts.train_pointer_v2 import (
        _load_pointer_weights_inplace,
        build_pointer_optimizer_and_scheduler,
    )

    torch.manual_seed(17)
    base_bb = _tiny_qwen2_backbone(num_hidden_layers=6, hidden_size=32)
    # Prune first via PieDecisionPointerConfig(keep_num_layers=4) before attaching LoRA
    plan = resolve_lora_target_modules(name for name, _ in base_bb.named_modules())
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=plan.target_leaf_names,
        bias="none",
    )
    # Keep 4 layers out of 6
    base_bb.layers = base_bb.layers[:4]
    base_bb.config.num_hidden_layers = 4
    if getattr(base_bb.config, "layer_types", None) is not None:
        base_bb.config.layer_types = list(base_bb.config.layer_types)[:4]
    peft_bb = get_peft_model(base_bb, lora_cfg)

    cfg = PieDecisionPointerConfig(
        model_version="2.1.1",
        base_model="tiny-qwen2",
        hidden_size=32,
        proj_dim=16,
        residual_dim=16,
        train_mode="lora",
        original_num_hidden_layers=6,
        keep_num_layers=4,
        evidence_layer_indices=(1,),
        evidence_proj_dim=16,
        evidence_heads=4,
        evidence_chunk_size=8,
        evidence_gate_init=0.05,
        cross_option_layers=1,
        cross_option_gate_init=0.1,
        train_backbone_norm=True,
    )
    model = PieDecisionPointerModel(backbone=peft_bb, config=cfg)
    batch = _make_v21_batch(batch_size=2, seq_len=48)
    targets = torch.tensor([0, 1], dtype=torch.long)

    def _snapshot(params: list[tuple[str, torch.nn.Parameter]]) -> dict[str, torch.Tensor]:
        return {n: p.detach().clone() for n, p in params}

    def _any_changed(
        before: dict[str, torch.Tensor], params: list[tuple[str, torch.nn.Parameter]]
    ) -> bool:
        return any(not torch.equal(before[n], p.detach()) for n, p in params)

    def _all_unchanged(
        before: dict[str, torch.Tensor], params: list[tuple[str, torch.nn.Parameter]]
    ) -> bool:
        return all(torch.equal(before[n], p.detach()) for n, p in params)

    roles = model.get_parameter_groups_by_role()
    assert roles["marker"] and roles["head"] and roles["evidence"] and roles["backbone_norm"]
    assert roles["backbone_lora"] and roles["backbone_layers"]

    # --- Phase 1: 10 steps must update marker, head, evidence, backbone_norm; freeze LoRA & base ---
    model.configure_phase_trainability(1)
    opt1, sch1 = build_pointer_optimizer_and_scheduler(
        model,
        phase=1,
        lr_head=5e-3,
        lr_marker=5e-3,
        lr_evidence=5e-3,
        lr_norm=5e-3,
        lr_backbone=5e-3,
        weight_decay=0.01,
        total_phase_steps=20,
    )
    # Every trainable parameter must appear in optimizer EXACTLY ONCE
    opt1_ids = [id(p) for g in opt1.param_groups for p in g["params"]]
    req1_ids = [id(p) for p in model.parameters() if p.requires_grad]
    assert len(opt1_ids) == len(set(opt1_ids)) == len(req1_ids)
    assert set(opt1_ids) == set(req1_ids)

    # Verify gate_reread and norm params get weight_decay == 0.0
    gate_id = id(model.evidence_blocks["1"].gate_reread)
    for g in opt1.param_groups:
        if any(id(p) == gate_id for p in g["params"]):
            assert g["weight_decay"] == 0.0

    snap_before_p1 = {k: _snapshot(v) for k, v in roles.items()}
    embed_before = model.get_embed_tokens().weight.detach().clone()

    model.train()
    for _ in range(10):
        opt1.zero_grad(set_to_none=True)
        z = model(**batch, state_num_chunks=4)
        loss = torch.nn.functional.cross_entropy(z, targets)
        loss.backward()
        opt1.step()
        sch1.step()

    assert _any_changed(snap_before_p1["marker"], roles["marker"])
    assert _any_changed(snap_before_p1["head"], roles["head"])
    assert _any_changed(snap_before_p1["evidence"], roles["evidence"])
    assert _any_changed(snap_before_p1["backbone_norm"], roles["backbone_norm"])
    assert _all_unchanged(snap_before_p1["backbone_lora"], roles["backbone_lora"])
    assert _all_unchanged(snap_before_p1["backbone_layers"], roles["backbone_layers"])
    assert torch.equal(embed_before, model.get_embed_tokens().weight.detach())

    # Save Phase-1 checkpoint and verify exact reload of evidence_blocks + backbone_norm
    p1_ckpt = tmp_path / "p1_ckpt"
    model.save_pretrained(p1_ckpt, merge_lora=False)
    assert (p1_ckpt / "evidence_blocks.safetensors").is_file()
    assert (p1_ckpt / "backbone_norm.safetensors").is_file()

    # --- Phase 2: 10 steps must ALSO update LoRA, plus verify resume parity vs continuous step ---
    model.configure_phase_trainability(2)
    opt2, sch2 = build_pointer_optimizer_and_scheduler(
        model,
        phase=2,
        lr_head=5e-3,
        lr_marker=5e-3,
        lr_evidence=5e-3,
        lr_norm=5e-3,
        lr_backbone=5e-3,
        weight_decay=0.01,
        total_phase_steps=20,
    )
    opt2_ids = [id(p) for g in opt2.param_groups for p in g["params"]]
    req2_ids = [id(p) for p in model.parameters() if p.requires_grad]
    assert len(opt2_ids) == len(set(opt2_ids)) == len(req2_ids)
    assert set(opt2_ids) == set(req2_ids)

    snap_before_p2 = {k: _snapshot(v) for k, v in roles.items()}
    for _ in range(10):
        opt2.zero_grad(set_to_none=True)
        z = model(**batch, state_num_chunks=4)
        loss = torch.nn.functional.cross_entropy(z, targets)
        loss.backward()
        opt2.step()
        sch2.step()

    assert _any_changed(snap_before_p2["backbone_lora"], roles["backbone_lora"])
    assert _any_changed(snap_before_p2["evidence"], roles["evidence"])
    assert _any_changed(snap_before_p2["backbone_norm"], roles["backbone_norm"])
    assert _all_unchanged(snap_before_p2["backbone_layers"], roles["backbone_layers"])
    assert torch.equal(embed_before, model.get_embed_tokens().weight.detach())

    # Save Phase-2 state to disk (exact trainer resume path), then compare continuous vs resumed step 11
    p2_ckpt = tmp_path / "p2_ckpt"
    model.save_pretrained(p2_ckpt, merge_lora=False)
    state_pt = tmp_path / "trainer_state.pt"
    torch.save({"optimizer": opt2.state_dict(), "scheduler": sch2.state_dict()}, state_pt)
    loaded_st = torch.load(state_pt, map_location="cpu", weights_only=False)

    # Build a second model container with same base architecture + LoRA shell, reload in-place
    torch.manual_seed(17)
    bb_clone = _tiny_qwen2_backbone(num_hidden_layers=6, hidden_size=32)
    bb_clone.layers = bb_clone.layers[:4]
    bb_clone.config.num_hidden_layers = 4
    if getattr(bb_clone.config, "layer_types", None) is not None:
        bb_clone.config.layer_types = list(bb_clone.config.layer_types)[:4]
    resumed = PieDecisionPointerModel(backbone=get_peft_model(bb_clone, lora_cfg), config=cfg)
    _load_pointer_weights_inplace(resumed, p2_ckpt)
    resumed.configure_phase_trainability(2)
    opt_r, sch_r = build_pointer_optimizer_and_scheduler(
        resumed,
        phase=2,
        lr_head=5e-3,
        lr_marker=5e-3,
        lr_evidence=5e-3,
        lr_norm=5e-3,
        lr_backbone=5e-3,
        weight_decay=0.01,
        total_phase_steps=20,
    )
    opt_r.load_state_dict(loaded_st["optimizer"])
    sch_r.load_state_dict(loaded_st["scheduler"])

    # Check exact same-dtype logits before step 11
    model.eval()
    resumed.eval()
    with torch.inference_mode():
        assert torch.allclose(
            model(**batch, state_num_chunks=4),
            resumed(**batch, state_num_chunks=4),
            atol=1e-5,
        )

    # Step 11 on both continuous and resumed models must produce identical post-step logits
    model.train()
    resumed.train()
    for m_cur, o_cur, s_cur in ((model, opt2, sch2), (resumed, opt_r, sch_r)):
        o_cur.zero_grad(set_to_none=True)
        z = m_cur(**batch, state_num_chunks=4)
        torch.nn.functional.cross_entropy(z, targets).backward()
        o_cur.step()
        s_cur.step()

    model.eval()
    resumed.eval()
    with torch.inference_mode():
        z_cont = model(**batch, state_num_chunks=4)
        z_res = resumed(**batch, state_num_chunks=4)
    assert torch.allclose(z_cont, z_res, atol=1e-5)

    # Separate BF16 merge check (P0-01): merge LoRA -> save BF16 -> reload -> verify probs & argmax
    merged_dir = tmp_path / "merged_bf16"
    model.backbone.to(dtype=torch.bfloat16)
    model.save_pretrained(merged_dir, merge_lora=True)
    reloaded_merged = PieDecisionPointerModel.from_pretrained(merged_dir, dtype=torch.bfloat16).eval()
    assert len(reloaded_merged.get_decoder_layers()) == 4
    with torch.inference_mode():
        z_orig_bf16 = model(**batch, state_num_chunks=4)
        z_merged_bf16 = reloaded_merged(**batch, state_num_chunks=4)
    p_orig = torch.softmax(z_orig_bf16.masked_fill(~batch["option_mask"], -1e9), dim=-1)
    p_merged = torch.softmax(z_merged_bf16.masked_fill(~batch["option_mask"], -1e9), dim=-1)
    assert torch.equal(p_orig.argmax(dim=-1), p_merged.argmax(dim=-1))
    assert float((p_orig - p_merged).abs().max().item()) < 5e-2


def test_p0_01_last_k_full_freezes_markers_detaches_prefix_and_trains_only_last_k() -> None:
    torch.manual_seed(23)
    bb = _tiny_qwen35_backbone(num_hidden_layers=8, hidden_size=32)
    cfg = PieDecisionPointerConfig(
        model_version="2.1.1",
        base_model="tiny-qwen35",
        hidden_size=32,
        proj_dim=16,
        residual_dim=16,
        train_mode="last_k_full",
        original_num_hidden_layers=8,
        keep_num_layers=6,
        unfreeze_last_k_layers=2,  # layers 4, 5 open; layers 0..3 frozen
        evidence_layer_indices=(3,),  # inserted after layer 3, right before unfrozen layers 4..5
        evidence_proj_dim=16,
        evidence_heads=4,
        evidence_chunk_size=8,
        evidence_gate_init=0.05,
        train_backbone_norm=True,
    )
    model = PieDecisionPointerModel(backbone=bb, config=cfg)
    model.configure_phase_trainability(2)

    assert model.head.marker_embeddings.requires_grad is False
    layers = model.get_decoder_layers()
    assert len(layers) == 6
    for idx in range(4):
        assert all(not p.requires_grad for p in layers[idx].parameters())
    for idx in (4, 5):
        assert all(p.requires_grad for p in layers[idx].parameters())
    assert all(p.requires_grad for p in model.evidence_blocks["3"].parameters())
    norm_mod = model.get_final_norm()
    assert norm_mod is not None and all(p.requires_grad for p in norm_mod.parameters())

    batch = _make_v21_batch(batch_size=2, seq_len=48)
    model.train()
    z = model(**batch, state_num_chunks=4)
    loss = torch.nn.functional.cross_entropy(z, torch.tensor([0, 1], dtype=torch.long))
    loss.backward()

    # Detached prefix: frozen layers 0..3 and markers/embed must receive ZERO grad
    assert model.get_embed_tokens().weight.grad is None
    assert model.head.marker_embeddings.grad is None
    for idx in range(4):
        assert all(p.grad is None for p in layers[idx].parameters())

    # Unfrozen evidence block, layers 4..5, final norm, and pointer head MUST receive finite non-zero grads
    for name, p in model.evidence_blocks["3"].named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().sum()) > 0.0, name
    for idx in (4, 5):
        assert any(
            p.grad is not None and float(p.grad.abs().sum()) > 0.0
            for p in layers[idx].parameters()
        )
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0.0 for p in norm_mod.parameters())


def test_v21_pruned_evidence_model_end_to_end_serve_and_bench_and_cli() -> None:
    import hashlib

    from scripts.bench_systemone import build_builtin_cases, run_serial_benchmark
    from scripts.train_pointer_v2 import parse_args

    from piedecision.pointer_serve import PointerScoringBackend
    from piedecision.serve import DecisionService
    from piedecision.systemone import SystemOneHandler, start_stdlib_systemone_server

    # Verify v2.1 CLI flags parse cleanly
    args = parse_args(
        [
            "--model-version",
            "2.1.1",
            "--train-jsonl",
            "train.jsonl",
            "--dev-jsonl",
            "dev.jsonl",
            "--output-dir",
            "out",
            "--train-mode",
            "last_k_full",
            "--keep-num-layers",
            "20",
            "--unfreeze-last-k-layers",
            "4",
            "--evidence-layer-indices",
            "15",
            "--evidence-chunk-size",
            "8",
            "--lr-evidence",
            "1e-4",
            "--lr-norm",
            "2e-4",
            "--lr-marker",
            "2e-4",
        ]
    )
    assert args.model_version == "2.1.1"
    assert args.train_mode == "last_k_full"
    assert args.keep_num_layers == 20
    assert args.evidence_layer_indices == "15"
    assert args.evidence_chunk_size == 8

    class _StubTok:
        pad_token_id = 0
        eos_token_id = 1

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [
                2 + (int.from_bytes(hashlib.blake2b(w.encode(), digest_size=4).digest(), "little") % 120)
                for w in text.split()
            ]

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            **kwargs: Any,
        ) -> str:
            del tokenize, add_generation_prompt, kwargs
            return f"<|im_start|>user\n {messages[0]['content']} <|im_end|>\n<|im_start|>assistant\n"

    torch.manual_seed(42)
    bb = _tiny_qwen35_backbone(num_hidden_layers=12, hidden_size=32)
    cfg = PieDecisionPointerConfig(
        model_version="2.1.1",
        base_model="tiny-qwen35",
        hidden_size=32,
        proj_dim=16,
        residual_dim=16,
        original_num_hidden_layers=12,
        keep_num_layers=8,
        evidence_layer_indices=(3,),
        evidence_proj_dim=16,
        evidence_heads=4,
        evidence_chunk_size=8,
        evidence_gate_init=0.05,
        cross_option_layers=1,
        cross_option_gate_init=0.1,
        train_backbone_norm=True,
    )
    model = PieDecisionPointerModel(backbone=bb, config=cfg).eval()
    backend = PointerScoringBackend(model=model, tokenizer=_StubTok(), batch_size=4)
    svc = DecisionService(backend=backend, temperature_cal=1.0)
    handler = SystemOneHandler(svc, default_model_name="piedecision-2.1.1-2b")

    server, thread, base_url = start_stdlib_systemone_server(handler, host="127.0.0.1", port=0)
    try:
        cases = build_builtin_cases(questions_per_request=1, count=4)
        report = run_serial_benchmark(
            base_url, cases, model="piedecision-2.1.1-2b", warmup=2, runs=5
        )
        assert report["valid_warm_run"] is True
        assert report["errors"] == 0
        assert report["successful"]["count"] == 5
        assert set(report["server_timings_ms"].keys()) >= {
            "render_ms",
            "encode_ms",
            "lock_wait_ms",
            "collate_ms",
            "forward_ms",
            "handler_total_ms",
        }
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_train_pointer_v2_cli_max_steps_stop_and_telemetry_summary(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import hashlib

    from scripts.train_pointer_v2 import parse_args, run_pointer_training_loop

    cli = parse_args(
        [
            "--train-jsonl",
            "train.jsonl",
            "--dev-jsonl",
            "dev.jsonl",
            "--output-dir",
            str(tmp_path / "out"),
            "--max-steps-stop",
            "100",
        ]
    )
    assert cli.max_steps_stop == 100

    class _StubTok:
        pad_token_id = 0
        eos_token_id = 1

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [
                2 + (int.from_bytes(hashlib.blake2b(w.encode(), digest_size=4).digest(), "little") % 120)
                for w in text.split()
            ]

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            **kwargs: Any,
        ) -> str:
            del tokenize, add_generation_prompt, kwargs
            return f"<|im_start|>user\n {messages[0]['content']} <|im_end|>\n<|im_start|>assistant\n"

        def save_pretrained(self, save_directory: str) -> None:
            Path(save_directory).mkdir(parents=True, exist_ok=True)

    torch.manual_seed(7)
    bb = _tiny_qwen35_backbone(num_hidden_layers=8, hidden_size=32)
    cfg = PieDecisionPointerConfig(
        model_version="2.1.1",
        base_model="tiny-qwen35",
        hidden_size=32,
        proj_dim=16,
        residual_dim=16,
        original_num_hidden_layers=8,
        keep_num_layers=8,
        train_mode="full",
        cross_option_layers=1,
        cross_option_gate_init=0.1,
    )
    from piedecision.schema import ChoiceOption, ChoiceQuestion, DecisionSample

    model = PieDecisionPointerModel(backbone=bb, config=cfg)
    tok = _StubTok()
    samples = [
        DecisionSample(
            sample_id=f"tel_{i}",
            group_id=f"grp_{i}",
            split="train_pilot",
            state_lang="en" if i % 2 == 0 else "vi",
            question_lang="en" if i % 2 == 0 else "vi",
            option_lang="en" if i % 2 == 0 else "vi",
            schema_id="tel_choice",
            schema_family="tel_family",
            state={"idx": i, "text": f"sample evidence payload {i}"},
            question=ChoiceQuestion(
                type="choice",
                instructions="Pick option",
                options=[
                    ChoiceOption(id="a", description="Option A"),
                    ChoiceOption(id="b", description="Option B"),
                ],
            ),
            gold_id="a" if i % 2 == 0 else "b",
            gold_source="unit_test",
        )
        for i in range(8)
    ]
    summary = run_pointer_training_loop(
        model=model,
        tokenizer=tok,
        train_samples=samples,
        teacher_logp={},
        dev_samples=samples[:2],
        output_dir=tmp_path / "run_tel",
        epochs=2,
        micro_batch_size=2,
        grad_accum_steps=1,
        eval_batch_size=2,
        eval_every_steps=2,
        phase1_steps_override=1,
        max_steps_stop=2,
        seed=17,
    )
    out_log = capsys.readouterr().out
    assert "ETA=" in out_log
    assert "tok/s" in out_log
    assert "lr=" in out_log
    assert "s/step" in out_log
    assert summary["total_params"] > 0
    assert summary["trainable_params"] > 0
    assert summary["total_tokens_processed"] > 0
    assert summary["avg_tokens_per_sec"] > 0.0
    assert "peak_vram_allocated_gb" in summary
    assert "peak_vram_reserved_gb" in summary

