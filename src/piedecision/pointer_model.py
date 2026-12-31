"""PieDecision v2-Pointer architecture: PieDecisionPointerHead & PieDecisionPointerModel.

Key invariants:
- No vocabulary resize and no lm_head: embed_tokens stays at native size and frozen.
- 3 learned structural marker vectors [OPT_START, OPT_END, DECIDE] are injected via inputs_embeds.
- Single type-agnostic pointer head (no question-type conditioning) with FP32 scoring math.
- Explicit right-padding gather at decide_positions and opt_end_positions.
- Optional v2.1 upgrades (strictly backward-compatible with v2.0 checkpoints):
  - Multi-layer weighted fusion over tapped decoder layers via zero-overhead gather hooks.
  - Set-equivariant bidirectional cross-option self-attention block with zero-init residual gates.
"""

from __future__ import annotations

import contextlib
import copy
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file
from torch import Tensor, nn

from piedecision.distill import resolve_lora_target_modules
from piedecision.evidence_block import EvidenceRereadBlock
from piedecision.pointer_prompts import (
    DEFAULT_POINTER_MAX_PROMPT_TOKENS,
    HYBRID_LETTER_CODES,
    HYBRID_POINTER_PROMPT_VERSION,
    MARKER_DECIDE,
    MARKER_OPT_END,
    MARKER_OPT_START,
    POINTER_PROMPT_VERSION,
    resolve_letter_code_token_ids,
)
from piedecision.tpu_utils import synchronize_accelerator

_MASK_LOGIT_FILL = -1e9
_MARKER_INIT_TEXTS = ("<option>", "</option>", "Decision:")


_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


def resolve_pointer_model_path(model_dir_or_repo_id: str | Path) -> Path:
    """Resolve a local directory or download a Hugging Face Hub repo snapshot if `owner/repo`."""
    local_path = Path(model_dir_or_repo_id)
    if local_path.exists():
        return local_path
    ref_str = str(model_dir_or_repo_id).strip().replace("\\", "/")
    if _HF_REPO_ID_RE.fullmatch(ref_str):
        from huggingface_hub import snapshot_download

        downloaded = snapshot_download(repo_id=ref_str)
        return Path(downloaded)
    return local_path


def resolve_layer_fusion_indices(
    num_hidden_layers: int,
    num_fusion_layers: int,
    *,
    stride: int = 4,
) -> tuple[int, ...]:
    """Select ascending 0-based decoder layer indices ending at the final layer.

    With `num_fusion_layers=4, stride=4`:
    - 24-layer Qwen3.5-0.8B -> `(11, 15, 19, 23)` (all 4 upper-half Full-Attention blocks)
    - 32-layer Qwen3.5-4B   -> `(19, 23, 27, 31)` (all 4 upper-half Full-Attention blocks)
    - Small test models (e.g. `L=2`) gracefully reduce stride so all available layers are tapped.
    """
    n_layers = int(num_hidden_layers)
    n_fuse = int(num_fusion_layers)
    step = int(stride)
    if n_layers < 1:
        raise ValueError(f"num_hidden_layers must be >= 1, got {n_layers}")
    if n_fuse < 1:
        raise ValueError(f"num_fusion_layers must be >= 1, got {n_fuse}")
    if step < 1:
        raise ValueError(f"stride must be >= 1, got {step}")

    if n_fuse == 1 or n_layers == 1:
        return (n_layers - 1,)

    eff_m = min(n_fuse, n_layers)
    eff_stride = step
    while (n_layers - 1) - (eff_m - 1) * eff_stride < 0 and eff_stride > 1:
        eff_stride -= 1
    return tuple(n_layers - 1 - (eff_m - 1 - i) * eff_stride for i in range(eff_m))


@dataclass(frozen=True)
class PieDecisionPointerConfig:
    """Serializable configuration for PieDecisionPointerModel checkpoints."""

    architecture: str = "PieDecisionPointerModel"
    model_version: str = "2.0"
    prompt_version: str = POINTER_PROMPT_VERSION
    base_model: str = "Qwen/Qwen3.5-0.8B"
    hidden_size: int = 1024
    proj_dim: int = 256
    residual_dim: int = 256
    max_prompt_tokens: int = DEFAULT_POINTER_MAX_PROMPT_TOKENS
    temperature_cal: float = 1.0
    train_mode: Literal["full", "lora", "last_k_full"] = "full"
    layer_fusion_indices: tuple[int, ...] = ()
    cross_option_layers: int = 0
    cross_option_heads: int = 4
    cross_option_ffn_dim: int = 0
    cross_option_gate_init: float = 0.0
    use_lm_anchor: bool = False
    bidirectional_full_attention: bool = False
    original_num_hidden_layers: int = 0
    keep_num_layers: int = 0
    unfreeze_last_k_layers: int = 0
    evidence_layer_indices: tuple[int, ...] = ()
    evidence_proj_dim: int = 256
    evidence_heads: int = 4
    evidence_chunk_size: int = 16
    evidence_gate_init: float = 0.01
    train_backbone_norm: bool = False

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["layer_fusion_indices"] = list(self.layer_fusion_indices)
        data["evidence_layer_indices"] = list(self.evidence_layer_indices)
        return data

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PieDecisionPointerConfig:
        train_mode_raw = str(raw.get("train_mode", "full"))
        if train_mode_raw not in ("full", "lora", "last_k_full"):
            raise ValueError(
                f"Unsupported train_mode={train_mode_raw!r}; expected 'full', 'lora', or 'last_k_full'"
            )
        train_mode: Literal["full", "lora", "last_k_full"] = (
            "lora"
            if train_mode_raw == "lora"
            else ("last_k_full" if train_mode_raw == "last_k_full" else "full")
        )
        raw_fusion = raw.get("layer_fusion_indices", ())
        fusion_indices = tuple(int(i) for i in raw_fusion) if raw_fusion else ()
        raw_evidence = raw.get("evidence_layer_indices", ())
        evidence_indices = tuple(int(i) for i in raw_evidence) if raw_evidence else ()
        return cls(
            architecture=str(raw.get("architecture", "PieDecisionPointerModel")),
            model_version=str(raw.get("model_version", "2.0")),
            prompt_version=str(raw.get("prompt_version", POINTER_PROMPT_VERSION)),
            base_model=str(raw.get("base_model", "Qwen/Qwen3.5-0.8B")),
            hidden_size=int(raw.get("hidden_size", 1024)),
            proj_dim=int(raw.get("proj_dim", 256)),
            residual_dim=int(raw.get("residual_dim", 256)),
            max_prompt_tokens=int(raw.get("max_prompt_tokens", DEFAULT_POINTER_MAX_PROMPT_TOKENS)),
            temperature_cal=float(raw.get("temperature_cal", 1.0)),
            train_mode=train_mode,
            layer_fusion_indices=fusion_indices,
            cross_option_layers=int(raw.get("cross_option_layers", 0)),
            cross_option_heads=int(raw.get("cross_option_heads", 4)),
            cross_option_ffn_dim=int(raw.get("cross_option_ffn_dim", 0)),
            cross_option_gate_init=float(raw.get("cross_option_gate_init", 0.0)),
            use_lm_anchor=bool(raw.get("use_lm_anchor", False)),
            bidirectional_full_attention=bool(raw.get("bidirectional_full_attention", False)),
            original_num_hidden_layers=int(raw.get("original_num_hidden_layers", 0)),
            keep_num_layers=int(raw.get("keep_num_layers", 0)),
            unfreeze_last_k_layers=int(raw.get("unfreeze_last_k_layers", 0)),
            evidence_layer_indices=evidence_indices,
            evidence_proj_dim=int(raw.get("evidence_proj_dim", 256)),
            evidence_heads=int(raw.get("evidence_heads", 4)),
            evidence_chunk_size=int(raw.get("evidence_chunk_size", 16)),
            evidence_gate_init=float(raw.get("evidence_gate_init", 0.01)),
            train_backbone_norm=bool(raw.get("train_backbone_norm", False)),
        )


class CrossOptionBlock(nn.Module):
    """Permutation-equivariant bidirectional Pre-LN self-attention + FFN over `[decide, opt_0..K-1]`.

    Uses shared role embeddings (`role_decide`, `role_option` — zero positional encodings) and
    zero-initialized scalar residual gates (`gate_attn`, `gate_ffn`) so step 0 preserves exact
    initial scaled dot-product scoring while letting options attend symmetrically to one another.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        ffn_dim: int = 512,
        *,
        gate_init: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.ffn_dim = int(ffn_dim)
        if self.dim % self.num_heads != 0:
            raise ValueError(
                f"proj_dim ({self.dim}) must be divisible by cross_option_heads ({self.num_heads})"
            )
        self.head_dim = self.dim // self.num_heads

        self.role_decide = nn.Parameter(torch.zeros(1, 1, self.dim))
        self.role_option = nn.Parameter(torch.zeros(1, 1, self.dim))
        self.norm1 = nn.RMSNorm(self.dim)
        self.qkv = nn.Linear(self.dim, 3 * self.dim, bias=False)
        self.out_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.gate_attn = nn.Parameter(torch.full((), float(gate_init)))

        self.norm2 = nn.RMSNorm(self.dim)
        ffn_out = nn.Linear(self.ffn_dim, self.dim)
        self.ffn = nn.Sequential(
            nn.Linear(self.dim, self.ffn_dim),
            nn.GELU(),
            ffn_out,
        )
        self.gate_ffn = nn.Parameter(torch.full((), float(gate_init)))
        if float(gate_init) != 0.0:
            # Small output-projection init preserves step-0 zero-shot stability while giving active step-1 grads.
            nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.02)
            nn.init.normal_(ffn_out.weight, mean=0.0, std=0.02)
            nn.init.zeros_(ffn_out.bias)

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        option_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Attend symmetrically across `[decide, opt_0, ..., opt_{K-1}]` respecting `option_mask`."""
        bsz, max_k, dim = k.shape
        seq_len = 1 + max_k

        # Token 0 (`decide`) is always valid, guaranteeing every row has >= 1 unmasked key (no NaNs).
        valid_tokens = torch.cat(
            [torch.ones((bsz, 1), dtype=torch.bool, device=k.device), option_mask],
            dim=1,
        )
        x = torch.cat([q.unsqueeze(1) + self.role_decide, k + self.role_option], dim=1)

        h = self.norm1(x)
        q_a, k_a, v_a = self.qkv(h).chunk(3, dim=-1)
        q_a = q_a.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k_a = k_a.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v_a = v_a.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q_a, k_a.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~valid_tokens[:, None, None, :], _MASK_LOGIT_FILL)
        attn = torch.softmax(scores, dim=-1)
        attn_out = torch.matmul(attn, v_a).transpose(1, 2).reshape(bsz, seq_len, dim)

        x = x + self.gate_attn * self.out_proj(attn_out)
        x = x + self.gate_ffn * self.ffn(self.norm2(x))
        return x[:, 0, :], x[:, 1:, :]


class PieDecisionPointerHead(nn.Module):
    """Type-agnostic FP32 pointer head with optional multi-layer fusion and cross-option attention."""

    def __init__(
        self,
        hidden_size: int,
        proj_dim: int = 256,
        residual_dim: int = 256,
        *,
        num_fusion_layers: int = 1,
        cross_option_layers: int = 0,
        cross_option_heads: int = 4,
        cross_option_ffn_dim: int = 0,
        cross_option_gate_init: float = 0.0,
        use_lm_anchor: bool = False,
        num_letter_codes: int = len(HYBRID_LETTER_CODES),
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.proj_dim = int(proj_dim)
        self.residual_dim = int(residual_dim)
        self.num_fusion_layers = max(1, int(num_fusion_layers))
        self.cross_option_layers = max(0, int(cross_option_layers))
        self.use_lm_anchor = bool(use_lm_anchor)

        self.norm_q = nn.RMSNorm(self.hidden_size)
        self.norm_k = nn.RMSNorm(self.hidden_size)
        self.w_q = nn.Linear(self.hidden_size, self.proj_dim, bias=False)
        self.w_k = nn.Linear(self.hidden_size, self.proj_dim, bias=False)

        final_linear = nn.Linear(self.residual_dim, 1)
        nn.init.zeros_(final_linear.weight)
        nn.init.zeros_(final_linear.bias)
        self.residual_mlp = nn.Sequential(
            nn.Linear(self.proj_dim, self.residual_dim),
            nn.GELU(),
            final_linear,
        )

        self.log_scale = nn.Parameter(torch.zeros(()))
        self.marker_embeddings = nn.Parameter(torch.zeros(3, self.hidden_size))

        if self.use_lm_anchor:
            self.register_buffer(
                "letter_lm_weight",
                torch.zeros(int(num_letter_codes), self.hidden_size, dtype=torch.float32),
            )
            self.log_lm_scale: nn.Parameter | None = nn.Parameter(torch.zeros(()))
        else:
            self.letter_lm_weight: Tensor | None = None
            self.log_lm_scale = None

        if self.num_fusion_layers > 1:
            self.layer_norms = nn.ModuleList(
                [nn.RMSNorm(self.hidden_size) for _ in range(self.num_fusion_layers)]
            )
            init_logits = torch.full((self.num_fusion_layers,), -1.0)
            init_logits[-1] = 0.0
            self.layer_logits_q: nn.Parameter | None = nn.Parameter(init_logits.clone())
            self.layer_logits_k: nn.Parameter | None = nn.Parameter(init_logits.clone())
        else:
            self.layer_norms = nn.ModuleList()
            self.layer_logits_q = None
            self.layer_logits_k = None

        resolved_ffn_dim = (
            int(cross_option_ffn_dim) if int(cross_option_ffn_dim) > 0 else 2 * self.proj_dim
        )
        self.cross_option_blocks = nn.ModuleList(
            [
                CrossOptionBlock(
                    self.proj_dim,
                    num_heads=cross_option_heads,
                    ffn_dim=resolved_ffn_dim,
                    gate_init=cross_option_gate_init,
                )
                for _ in range(self.cross_option_layers)
            ]
        )

    @torch.no_grad()
    def set_letter_lm_weight(self, weight: Tensor) -> None:
        """Populate frozen FP32 pretrained `lm_head` letter rows `[26, hidden_size]`."""
        if self.letter_lm_weight is None:
            raise RuntimeError("set_letter_lm_weight called when use_lm_anchor=False")
        if tuple(weight.shape) != tuple(self.letter_lm_weight.shape):
            raise ValueError(
                f"Expected letter_lm_weight shape {tuple(self.letter_lm_weight.shape)}, "
                f"got {tuple(weight.shape)}"
            )
        self.letter_lm_weight.copy_(
            weight.detach().to(device=self.letter_lm_weight.device, dtype=torch.float32)
        )

    def fuse_layers(
        self,
        h_decide_layers: Tensor,
        h_options_layers: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Apply per-layer RMSNorm in FP32 and learned softmax fusion for query and option states."""
        if self.layer_logits_q is None or self.layer_logits_k is None:
            raise RuntimeError("fuse_layers called when num_fusion_layers <= 1")
        if h_decide_layers.shape[1] != self.num_fusion_layers:
            raise ValueError(
                f"Expected {self.num_fusion_layers} fusion layers, got {h_decide_layers.shape[1]}"
            )

        w_q = torch.softmax(self.layer_logits_q.float(), dim=0)
        w_k = torch.softmax(self.layer_logits_k.float(), dim=0)

        h_d_fp32 = h_decide_layers.float()
        h_k_fp32 = h_options_layers.float()

        normed_d = torch.stack(
            [norm(h_d_fp32[:, i, :]) for i, norm in enumerate(self.layer_norms)],
            dim=1,
        )
        normed_k = torch.stack(
            [norm(h_k_fp32[:, i, :, :]) for i, norm in enumerate(self.layer_norms)],
            dim=1,
        )
        fused_d = (normed_d * w_q.view(1, -1, 1)).sum(dim=1)
        fused_k = (normed_k * w_k.view(1, -1, 1, 1)).sum(dim=1)
        return fused_d, fused_k

    def forward(
        self,
        h_decide: Tensor,
        h_options: Tensor,
        option_mask: Tensor,
        *,
        option_code_indices: Tensor | None = None,
        has_lm_anchor: Tensor | None = None,
        return_components: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor, Tensor | None]:
        """Score each option hidden state against h_decide in FP32, optionally anchored by pretrained lm_head."""
        if self.num_fusion_layers > 1 and h_decide.ndim == 3 and h_options.ndim == 4:
            h_d, h_k = self.fuse_layers(h_decide, h_options)
            h_d_raw = h_decide[:, -1, :].float()
        else:
            h_d = h_decide.float()
            h_k = h_options.float()
            h_d_raw = h_d

        q = self.w_q(self.norm_q(h_d))
        k = self.w_k(self.norm_k(h_k))

        for block in self.cross_option_blocks:
            q, k = block(q, k, option_mask)

        interaction = k * q.unsqueeze(1)
        dot = interaction.sum(dim=-1) / math.sqrt(self.proj_dim)
        res = self.residual_mlp(interaction).squeeze(-1)
        scale = torch.exp(self.log_scale.clamp(-3.0, 2.0))
        z_ptr_raw = scale * (dot + res)
        z_ptr = torch.where(option_mask, z_ptr_raw, torch.full_like(z_ptr_raw, _MASK_LOGIT_FILL))

        if (
            self.use_lm_anchor
            and self.letter_lm_weight is not None
            and self.log_lm_scale is not None
            and option_code_indices is not None
        ):
            all_letter_logits = F.linear(h_d_raw, self.letter_lm_weight.float())
            safe_codes = option_code_indices.clamp(min=0, max=self.letter_lm_weight.shape[0] - 1)
            lm_raw = all_letter_logits.gather(1, safe_codes)

            valid_f = option_mask.float()
            denom = valid_f.sum(dim=-1, keepdim=True).clamp(min=1.0)

            lm_mean = (lm_raw * valid_f).sum(dim=-1, keepdim=True) / denom
            lm_centered = torch.where(option_mask, lm_raw - lm_mean, torch.zeros_like(lm_raw))

            ptr_zeroed = torch.where(option_mask, z_ptr_raw, torch.zeros_like(z_ptr_raw))
            ptr_mean = ptr_zeroed.sum(dim=-1, keepdim=True) / denom
            ptr_centered = torch.where(option_mask, z_ptr_raw - ptr_mean, torch.zeros_like(z_ptr_raw))

            lm_scale = torch.exp(self.log_lm_scale.clamp(-3.0, 2.0))
            z_lm_scaled = torch.where(
                option_mask, lm_scale * lm_centered, torch.full_like(lm_centered, _MASK_LOGIT_FILL)
            )
            z_comb = torch.where(
                option_mask,
                lm_scale * lm_centered + ptr_centered,
                torch.full_like(z_ptr_raw, _MASK_LOGIT_FILL),
            )
            if has_lm_anchor is not None:
                row_active = has_lm_anchor.bool()
            else:
                row_active = ((option_code_indices >= 0) | (~option_mask)).all(dim=-1)
            z_out = torch.where(row_active.unsqueeze(-1), z_comb, z_ptr)
            if return_components:
                return z_out, z_ptr, z_lm_scaled
            return z_out

        if return_components:
            return z_ptr, z_ptr, None
        return z_ptr

    @torch.no_grad()
    def get_diagnostics(self) -> dict[str, Any]:
        """Return lightweight scalar diagnostics (lm/ptr scales, fusion weights, cross-option gates)."""
        info: dict[str, Any] = {
            "scale": round(float(torch.exp(self.log_scale.clamp(-3.0, 2.0)).item()), 4),
        }
        if self.log_lm_scale is not None:
            info["lm_scale"] = round(
                float(torch.exp(self.log_lm_scale.clamp(-3.0, 2.0)).item()), 4
            )
        if self.layer_logits_q is not None and self.layer_logits_k is not None:
            info["layer_weights_q"] = [
                round(float(x), 4) for x in torch.softmax(self.layer_logits_q.float(), dim=0).tolist()
            ]
            info["layer_weights_k"] = [
                round(float(x), 4) for x in torch.softmax(self.layer_logits_k.float(), dim=0).tolist()
            ]
        if self.cross_option_blocks:
            info["cross_option_gates"] = [
                {
                    "gate_attn": round(float(blk.gate_attn.item()), 4),
                    "gate_ffn": round(float(blk.gate_ffn.item()), 4),
                }
                for blk in self.cross_option_blocks
            ]
        return info

    @torch.no_grad()
    def init_markers_from_embeddings(
        self,
        embed_tokens: nn.Embedding,
        tokenizer: Any,
    ) -> None:
        """Initialize [OPT_START, OPT_END, DECIDE] marker vectors from mean token embeddings."""
        weight = embed_tokens.weight.detach().float()
        vocab_size = weight.shape[0]
        fallback = weight.mean(dim=0)

        for idx, text in enumerate(_MARKER_INIT_TEXTS):
            try:
                raw_ids = tokenizer.encode(text, add_special_tokens=False)
            except TypeError:
                raw_ids = tokenizer.encode(text)
            valid_ids = [int(i) for i in raw_ids if 0 <= int(i) < vocab_size]
            vec = weight[valid_ids].mean(dim=0) if valid_ids else fallback
            self.marker_embeddings[idx].copy_(vec.to(device=self.marker_embeddings.device))


def _load_base_text_backbone_and_lm_head(
    base_model: str,
    *,
    dtype: Any = None,
    device_map: Any = None,
) -> tuple[nn.Module, Tensor | None]:
    """Load base CausalLM, extract its text-only backbone (.model) and output weight, and drop lm_head."""
    from transformers import AutoConfig, AutoModelForCausalLM

    load_kwargs: dict[str, Any] = {}
    if dtype is not None:
        load_kwargs["dtype"] = dtype
    if device_map is not None:
        load_kwargs["device_map"] = device_map

    model_type = ""
    try:
        model_type = str(getattr(AutoConfig.from_pretrained(base_model), "model_type", "") or "")
    except Exception:
        model_type = ""

    full_lm: Any
    if model_type in ("qwen3_5", "qwen3_5_text"):
        from transformers import Qwen3_5ForCausalLM

        try:
            full_lm = Qwen3_5ForCausalLM.from_pretrained(base_model, use_kernels=False, **load_kwargs)
        except TypeError:
            full_lm = Qwen3_5ForCausalLM.from_pretrained(base_model, **load_kwargs)
    else:
        full_lm = AutoModelForCausalLM.from_pretrained(base_model, **load_kwargs)

    lm_head_weight: Tensor | None = None
    out_emb = full_lm.get_output_embeddings() if hasattr(full_lm, "get_output_embeddings") else None
    if out_emb is not None and hasattr(out_emb, "weight"):
        lm_head_weight = out_emb.weight.detach()
    elif hasattr(full_lm, "lm_head") and hasattr(full_lm.lm_head, "weight"):
        lm_head_weight = full_lm.lm_head.weight.detach()

    backbone = getattr(full_lm, "model", full_lm)
    if lm_head_weight is None and hasattr(backbone, "get_input_embeddings"):
        in_emb = backbone.get_input_embeddings()
        if in_emb is not None and hasattr(in_emb, "weight"):
            lm_head_weight = in_emb.weight.detach()
    return backbone, lm_head_weight


def _load_base_text_backbone(
    base_model: str,
    *,
    dtype: Any = None,
    device_map: Any = None,
) -> nn.Module:
    """Load base CausalLM and extract its text-only backbone (.model), discarding lm_head."""
    backbone, _ = _load_base_text_backbone_and_lm_head(
        base_model, dtype=dtype, device_map=device_map
    )
    return backbone


def _apply_bidirectional_full_attention(backbone: nn.Module, enabled: bool) -> int:
    """Toggle bidirectional attention on full-attention layers (LLM2Vec/MAGNET style).

    In HF transformers v5, setting `config.is_causal = False` switches `create_causal_mask`
    to `create_bidirectional_mask` on `full_attention` layers while keeping Qwen3.5's
    `linear_attention` (Gated DeltaNet) layers untouched. Also sets `mod.is_causal = False`
    on attention modules so SDPA never forces causal masking on unpadded batches.
    Returns the number of attention modules updated.
    """
    if not enabled:
        return 0
    base: Any = backbone.get_base_model() if hasattr(backbone, "get_base_model") else backbone
    for cfg in (getattr(backbone, "config", None), getattr(base, "config", None)):
        if cfg is not None:
            cfg.is_causal = False
            text_cfg = getattr(cfg, "text_config", None)
            if text_cfg is not None:
                text_cfg.is_causal = False
    updated = 0
    for mod in base.modules():
        if hasattr(mod, "is_causal") and isinstance(mod.is_causal, bool):
            mod.is_causal = False
            updated += 1
    return updated


def _resolve_inner_decoder_model(backbone: nn.Module) -> Any:
    """Locate the inner HF text model owning `.layers`, `.norm`, and `.rotary_emb`."""
    mod: Any = backbone
    if hasattr(mod, "get_base_model"):
        mod = mod.get_base_model()
    if isinstance(getattr(mod, "layers", None), nn.ModuleList):
        return mod
    inner = getattr(mod, "model", None)
    if inner is not None and isinstance(getattr(inner, "layers", None), nn.ModuleList):
        return inner
    raise AttributeError(
        f"Could not locate decoder layers on backbone of type {type(backbone).__name__}"
    )


def _prune_backbone_layers(backbone: nn.Module, keep_num_layers: int) -> int:
    """Truncate backbone decoder layers to `keep_num_layers` and sync HF configs."""
    keep = int(keep_num_layers)
    inner = _resolve_inner_decoder_model(backbone)
    orig_len = len(inner.layers)
    if keep <= 0 or keep > orig_len:
        raise ValueError(f"keep_num_layers={keep} must be in [1, {orig_len}]")
    if keep < orig_len:
        inner.layers = inner.layers[:keep]
    base: Any = backbone.get_base_model() if hasattr(backbone, "get_base_model") else backbone
    for cfg in (
        getattr(backbone, "config", None),
        getattr(base, "config", None),
        getattr(inner, "config", None),
    ):
        if cfg is None:
            continue
        cfg.num_hidden_layers = keep
        if getattr(cfg, "layer_types", None) is not None:
            cfg.layer_types = list(cfg.layer_types)[:keep]
        text_cfg = getattr(cfg, "text_config", None)
        if text_cfg is not None:
            text_cfg.num_hidden_layers = keep
            if getattr(text_cfg, "layer_types", None) is not None:
                text_cfg.layer_types = list(text_cfg.layer_types)[:keep]
    return orig_len


class PieDecisionPointerModel(nn.Module):
    """Backbone-only transformer + optional EvidenceRereadBlocks + PieDecisionPointerHead."""

    def __init__(
        self,
        backbone: nn.Module,
        config: PieDecisionPointerConfig,
        head: PieDecisionPointerHead | None = None,
        evidence_blocks: nn.ModuleDict | None = None,
    ) -> None:
        super().__init__()
        if hasattr(backbone, "lm_head"):
            raise ValueError(
                "PieDecisionPointerModel requires a backbone without lm_head; pass model.model instead."
            )
        self.backbone = backbone
        self.config = config
        if config.keep_num_layers > 0:
            inner_layers = _resolve_inner_decoder_model(self.backbone).layers
            if len(inner_layers) != config.keep_num_layers:
                _prune_backbone_layers(self.backbone, config.keep_num_layers)

        num_kept = len(self.get_decoder_layers())
        for ev_idx in config.evidence_layer_indices:
            if not (0 <= int(ev_idx) < num_kept):
                raise ValueError(
                    f"evidence_layer_index {ev_idx} out of range for backbone with {num_kept} kept layers"
                )

        num_fusion = len(config.layer_fusion_indices) if len(config.layer_fusion_indices) > 1 else 1
        self.head = (
            head
            if head is not None
            else PieDecisionPointerHead(
                hidden_size=config.hidden_size,
                proj_dim=config.proj_dim,
                residual_dim=config.residual_dim,
                num_fusion_layers=num_fusion,
                cross_option_layers=config.cross_option_layers,
                cross_option_heads=config.cross_option_heads,
                cross_option_ffn_dim=config.cross_option_ffn_dim,
                cross_option_gate_init=config.cross_option_gate_init,
                use_lm_anchor=config.use_lm_anchor,
            )
        )
        if evidence_blocks is not None:
            self.evidence_blocks = evidence_blocks
        else:
            self.evidence_blocks = nn.ModuleDict(
                {
                    str(int(idx)): EvidenceRereadBlock(
                        hidden_size=config.hidden_size,
                        proj_dim=config.evidence_proj_dim,
                        num_heads=config.evidence_heads,
                        chunk_size=config.evidence_chunk_size,
                        gate_init=config.evidence_gate_init,
                    )
                    for idx in config.evidence_layer_indices
                }
            )

        # Align pointer head & evidence blocks onto backbone's device while preserving FP32 precision.
        backbone_param = next(self.backbone.parameters(), None)
        if backbone_param is not None:
            self.head.to(device=backbone_param.device, dtype=torch.float32)
            if len(self.evidence_blocks) > 0:
                self.evidence_blocks.to(device=backbone_param.device, dtype=torch.float32)

        # Always keep native vocabulary embeddings frozen.
        self.get_embed_tokens().weight.requires_grad_(False)
        if config.bidirectional_full_attention:
            _apply_bidirectional_full_attention(self.backbone, True)

    def to(self, *args: Any, **kwargs: Any) -> PieDecisionPointerModel:
        """Move model across devices/dtypes while keeping `head` & `evidence_blocks` strictly in FP32."""
        super().to(*args, **kwargs)
        if any(p.dtype != torch.float32 for p in self.head.parameters()):
            self.head.to(dtype=torch.float32)
        if len(self.evidence_blocks) > 0 and any(
            p.dtype != torch.float32 for p in self.evidence_blocks.parameters()
        ):
            self.evidence_blocks.to(dtype=torch.float32)
        return self

    def get_embed_tokens(self) -> nn.Embedding:
        """Resolve the underlying token embedding table through PEFT or HF wrappers."""
        mod: Any = self.backbone
        if hasattr(mod, "get_base_model"):
            mod = mod.get_base_model()
        embed = getattr(mod, "embed_tokens", None)
        if isinstance(embed, nn.Embedding):
            return embed
        inner = getattr(mod, "model", None)
        if inner is not None:
            embed = getattr(inner, "embed_tokens", None)
            if isinstance(embed, nn.Embedding):
                return embed
        if hasattr(mod, "get_input_embeddings"):
            embed = mod.get_input_embeddings()
            if isinstance(embed, nn.Embedding):
                return embed
        raise AttributeError(f"Could not locate embed_tokens on backbone of type {type(self.backbone).__name__}")

    def get_decoder_layers(self) -> nn.ModuleList:
        """Resolve the underlying transformer decoder layers list through PEFT or HF wrappers."""
        return _resolve_inner_decoder_model(self.backbone).layers

    def get_final_norm(self) -> nn.Module | None:
        """Resolve the final backbone RMSNorm / LayerNorm module through PEFT or HF wrappers."""
        inner = _resolve_inner_decoder_model(self.backbone)
        norm = getattr(inner, "norm", None)
        return norm if isinstance(norm, nn.Module) else None

    def get_evidence_diagnostics(self) -> dict[str, dict[str, float]]:
        """Return scalar diagnostics for all attached `EvidenceRereadBlock` modules."""
        return {
            key: blk.get_diagnostics()
            for key, blk in self.evidence_blocks.items()
            if isinstance(blk, EvidenceRereadBlock)
        }

    def get_parameter_groups_by_role(self) -> dict[str, list[tuple[str, nn.Parameter]]]:
        """Partition all managed parameters into mutually exclusive optimization roles (P0-01)."""
        embed_weight = self.get_embed_tokens().weight
        norm_mod = self.get_final_norm()
        norm_ids = {id(p) for p in norm_mod.parameters()} if norm_mod is not None else set()

        groups: dict[str, list[tuple[str, nn.Parameter]]] = {
            "marker": [],
            "head": [],
            "evidence": [],
            "backbone_norm": [],
            "backbone_lora": [],
            "backbone_layers": [],
        }
        seen: set[int] = {id(embed_weight)}

        for name, param in self.head.named_parameters():
            pid = id(param)
            if pid in seen:
                continue
            seen.add(pid)
            if name == "marker_embeddings":
                groups["marker"].append((f"head.{name}", param))
            else:
                groups["head"].append((f"head.{name}", param))

        for name, param in self.evidence_blocks.named_parameters():
            pid = id(param)
            if pid in seen:
                continue
            seen.add(pid)
            groups["evidence"].append((f"evidence_blocks.{name}", param))

        if norm_mod is not None:
            for name, param in norm_mod.named_parameters():
                pid = id(param)
                if pid in seen:
                    continue
                seen.add(pid)
                groups["backbone_norm"].append((f"backbone.norm.{name}", param))

        for name, param in self.backbone.named_parameters():
            pid = id(param)
            if pid in seen or pid in norm_ids:
                continue
            seen.add(pid)
            if "lora_" in name:
                groups["backbone_lora"].append((f"backbone.{name}", param))
            else:
                groups["backbone_layers"].append((f"backbone.{name}", param))

        return groups

    def _compute_first_trainable_layer_index(self) -> int:
        """Return 0-based index of the earliest decoder layer holding a trainable parameter."""
        layers = self.get_decoder_layers()
        for idx, layer in enumerate(layers):
            if any(p.requires_grad for p in layer.parameters()):
                return idx
        return len(layers)

    def _run_backbone_decoder_loop(
        self,
        *,
        inputs_embeds: Tensor,
        attention_mask: Tensor,
        state_spans: Tensor | None,
        query_positions: Tensor | None,
        query_valid: Tensor | None,
        state_num_chunks: int | None,
        fusion_indices: tuple[int, ...],
        opt_end_positions: Tensor,
        decide_positions: Tensor,
        detach_after_layer: int | None,
    ) -> tuple[Tensor, dict[int, Tensor], dict[int, Tensor]]:
        """Direct decoder-layer loop executing `EvidenceRereadBlock` without hooks and with prefix detach."""
        from transformers.masking_utils import (
            create_causal_mask,
            create_sliding_window_causal_mask,
        )

        inner = _resolve_inner_decoder_model(self.backbone)
        layers = inner.layers
        num_layers = len(layers)
        bsz, seq_len, _ = inputs_embeds.shape
        device = inputs_embeds.device

        layer_types = getattr(inner.config, "layer_types", None)
        is_qwen35 = getattr(inner.config, "model_type", "") in (
            "qwen3_5",
            "qwen3_5_text",
        ) or (layer_types is not None and "linear_attention" in layer_types)

        if is_qwen35:
            from transformers.models.qwen3_5.modeling_qwen3_5 import (
                create_recurrent_attention_mask,
            )

            pos_4d = torch.arange(seq_len, device=device).view(1, 1, -1).expand(4, bsz, -1)
            text_position_ids: Tensor | None = pos_4d[0]
            rope_position_ids = pos_4d[1:]
            mask_kwargs = {
                "config": inner.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": None,
                "position_ids": text_position_ids,
            }
            mask_mapping: dict[str, Any] = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }
            position_embeddings = inner.rotary_emb(inputs_embeds, rope_position_ids)
        else:
            pos_2d = torch.arange(seq_len, device=device).unsqueeze(0)
            text_position_ids = pos_2d
            mask_kwargs = {
                "config": inner.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": None,
                "position_ids": pos_2d,
            }
            mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
            }
            if getattr(inner, "has_sliding_layers", False):
                mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(
                    **mask_kwargs
                )
            position_embeddings = inner.rotary_emb(inputs_embeds, pos_2d)

        hidden_states = inputs_embeds
        fusion_set = set(fusion_indices)
        last_idx = num_layers - 1
        bsz_idx = torch.arange(bsz, device=device)
        captured_d: dict[int, Tensor] = {}
        captured_k: dict[int, Tensor] = {}
        resolved_chunks = (
            int(state_num_chunks)
            if state_num_chunks is not None
            else max(1, math.ceil(seq_len / self.config.evidence_chunk_size))
        )

        for i in range(num_layers):
            decoder_layer = layers[i]
            attn_mask_i = (
                mask_mapping[layer_types[i]]
                if layer_types is not None
                else mask_mapping["full_attention"]
            )
            layer_no_grad = detach_after_layer is not None and i <= detach_after_layer
            layer_ctx = torch.no_grad() if layer_no_grad else contextlib.nullcontext()
            with layer_ctx:
                out_i = decoder_layer(
                    hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attn_mask_i,
                    position_ids=text_position_ids,
                    cache=None,
                    use_cache=False,
                )
                hidden_states = out_i[0] if isinstance(out_i, tuple) else out_i

            if detach_after_layer is not None and i == detach_after_layer:
                hidden_states = hidden_states.detach()

            ev_key = str(i)
            if (
                ev_key in self.evidence_blocks
                and state_spans is not None
                and query_positions is not None
                and query_valid is not None
            ):
                ev_blk = self.evidence_blocks[ev_key]
                hidden_states = ev_blk(
                    hidden_states,
                    state_spans,
                    query_positions,
                    query_valid,
                    num_chunks=resolved_chunks,
                    inplace_if_inference=True,
                )

            if i in fusion_set and i != last_idx:
                captured_d[i] = hidden_states[bsz_idx, decide_positions]
                captured_k[i] = hidden_states[bsz_idx.unsqueeze(1), opt_end_positions]

        hidden_states = inner.norm(hidden_states)
        if last_idx in fusion_set:
            captured_d[last_idx] = hidden_states[bsz_idx, decide_positions]
            captured_k[last_idx] = hidden_states[bsz_idx.unsqueeze(1), opt_end_positions]

        return hidden_states, captured_d, captured_k

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        marker_types: Tensor,
        opt_end_positions: Tensor,
        option_mask: Tensor,
        decide_positions: Tensor,
        *,
        option_code_indices: Tensor | None = None,
        has_lm_anchor: Tensor | None = None,
        return_components: bool = False,
        state_spans: Tensor | None = None,
        state_num_chunks: int | None = None,
    ) -> Tensor | tuple[Tensor, Tensor, Tensor | None]:
        """Run backbone with optional marker injection, EvidenceRereadBlocks, and pointer scoring."""
        embed_tokens = self.get_embed_tokens()
        base_embeds = embed_tokens(input_ids)

        uses_markers = self.config.prompt_version == POINTER_PROMPT_VERSION
        inputs_embeds = base_embeds
        if uses_markers:
            markers = self.head.marker_embeddings.to(
                dtype=base_embeds.dtype,
                device=base_embeds.device,
            )
            for marker_id, marker_idx in (
                (MARKER_OPT_START, 0),
                (MARKER_OPT_END, 1),
                (MARKER_DECIDE, 2),
            ):
                mask = (marker_types == marker_id).unsqueeze(-1)
                inputs_embeds = torch.where(mask, markers[marker_idx], inputs_embeds)

        has_evidence = len(self.evidence_blocks) > 0 and state_spans is not None
        fusion_indices = self.config.layer_fusion_indices
        detach_after_layer: int | None = None
        run_backbone_no_grad = False

        if self.training:
            marker_trainable = uses_markers and bool(self.head.marker_embeddings.requires_grad)
            first_trainable_layer = self._compute_first_trainable_layer_index()
            num_kept_layers = len(self.get_decoder_layers())
            layers_trainable = first_trainable_layer < num_kept_layers
            ev_trainable = has_evidence and any(
                p.requires_grad for p in self.evidence_blocks.parameters()
            )
            norm_mod = self.get_final_norm()
            norm_trainable = norm_mod is not None and any(
                p.requires_grad for p in norm_mod.parameters()
            )

            if not marker_trainable and not layers_trainable and not ev_trainable and not norm_trainable:
                run_backbone_no_grad = True
            elif not marker_trainable and (layers_trainable or ev_trainable or norm_trainable):
                if first_trainable_layer > 0:
                    candidates = [first_trainable_layer - 1]
                    if ev_trainable:
                        candidates.append(min(int(k) for k in self.evidence_blocks))
                    detach_after_layer = min(candidates)
                elif not inputs_embeds.requires_grad:
                    inputs_embeds = inputs_embeds.requires_grad_(True)
            elif layers_trainable and not inputs_embeds.requires_grad:
                inputs_embeds = inputs_embeds.requires_grad_(True)

        use_direct_loop = has_evidence or detach_after_layer is not None
        if use_direct_loop:
            bsz = input_ids.shape[0]
            query_positions: Tensor | None = None
            query_valid: Tensor | None = None
            if has_evidence:
                query_positions = torch.cat(
                    [opt_end_positions, decide_positions.unsqueeze(1)], dim=1
                )
                query_valid = torch.cat(
                    [
                        option_mask,
                        torch.ones((bsz, 1), dtype=torch.bool, device=option_mask.device),
                    ],
                    dim=1,
                )
            backbone_ctx = torch.no_grad() if run_backbone_no_grad else contextlib.nullcontext()
            with backbone_ctx:
                hidden, captured_d, captured_k = self._run_backbone_decoder_loop(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    state_spans=state_spans,
                    query_positions=query_positions,
                    query_valid=query_valid,
                    state_num_chunks=state_num_chunks,
                    fusion_indices=fusion_indices if len(fusion_indices) > 1 else (),
                    opt_end_positions=opt_end_positions,
                    decide_positions=decide_positions,
                    detach_after_layer=detach_after_layer,
                )
            if len(fusion_indices) > 1:
                h_d_stack = torch.stack([captured_d[idx] for idx in fusion_indices], dim=1)
                h_k_stack = torch.stack([captured_k[idx] for idx in fusion_indices], dim=1)
                return self.head(
                    h_d_stack,
                    h_k_stack,
                    option_mask,
                    option_code_indices=option_code_indices,
                    has_lm_anchor=has_lm_anchor,
                    return_components=return_components,
                )
            bsz_idx = torch.arange(hidden.shape[0], device=hidden.device)
            h_d = hidden[bsz_idx, decide_positions]
            h_k = hidden[bsz_idx.unsqueeze(1), opt_end_positions]
            return self.head(
                h_d,
                h_k,
                option_mask,
                option_code_indices=option_code_indices,
                has_lm_anchor=has_lm_anchor,
                return_components=return_components,
            )

        backbone_ctx = torch.no_grad() if run_backbone_no_grad else contextlib.nullcontext()
        if len(fusion_indices) > 1:
            layers = self.get_decoder_layers()
            num_layers = len(layers)
            last_idx = num_layers - 1
            for idx in fusion_indices:
                if not (0 <= idx < num_layers):
                    raise ValueError(
                        f"layer_fusion_index {idx} out of range for backbone with {num_layers} layers"
                    )

            bsz_idx = torch.arange(input_ids.shape[0], device=input_ids.device)
            captured_d = {}
            captured_k = {}
            handles: list[Any] = []

            def _make_gather_hook(layer_idx: int) -> Any:
                def _hook(_mod: nn.Module, _inp: Any, output: Any) -> None:
                    hs = output[0] if isinstance(output, tuple) else output
                    captured_d[layer_idx] = hs[bsz_idx, decide_positions]
                    captured_k[layer_idx] = hs[bsz_idx.unsqueeze(1), opt_end_positions]

                return _hook

            try:
                for idx in fusion_indices:
                    if idx != last_idx:
                        handles.append(layers[idx].register_forward_hook(_make_gather_hook(idx)))
                with backbone_ctx:
                    out = self.backbone(
                        inputs_embeds=inputs_embeds,
                        attention_mask=attention_mask,
                        use_cache=False,
                    )
            finally:
                for handle in handles:
                    handle.remove()

            if last_idx in fusion_indices:
                hidden = out.last_hidden_state
                captured_d[last_idx] = hidden[bsz_idx, decide_positions]
                captured_k[last_idx] = hidden[bsz_idx.unsqueeze(1), opt_end_positions]

            h_d_stack = torch.stack([captured_d[idx] for idx in fusion_indices], dim=1)
            h_k_stack = torch.stack([captured_k[idx] for idx in fusion_indices], dim=1)
            return self.head(
                h_d_stack,
                h_k_stack,
                option_mask,
                option_code_indices=option_code_indices,
                has_lm_anchor=has_lm_anchor,
                return_components=return_components,
            )

        with backbone_ctx:
            out = self.backbone(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                use_cache=False,
            )
        hidden = out.last_hidden_state
        bsz_idx = torch.arange(hidden.shape[0], device=hidden.device)
        h_d = hidden[bsz_idx, decide_positions]
        h_k = hidden[bsz_idx.unsqueeze(1), opt_end_positions]
        return self.head(
            h_d,
            h_k,
            option_mask,
            option_code_indices=option_code_indices,
            has_lm_anchor=has_lm_anchor,
            return_components=return_components,
        )

    def configure_phase_trainability(self, phase: Literal[1, 2]) -> None:
        """Configure exact requires_grad flags per optimization role for Phase 1 or Phase 2 (P0-01)."""
        if phase not in (1, 2):
            raise ValueError(f"Unsupported phase={phase!r}; expected 1 or 2")

        embed_weight = self.get_embed_tokens().weight
        embed_weight.requires_grad_(False)

        # Head and EvidenceRereadBlocks are always trainable in both Phase 1 and Phase 2
        for param in self.head.parameters():
            param.requires_grad_(True)
        for param in self.evidence_blocks.parameters():
            param.requires_grad_(True)

        # Freeze entire backbone first, then selectively enable authorized roles
        for param in self.backbone.parameters():
            param.requires_grad_(False)

        train_norm_p1 = bool(
            self.config.train_backbone_norm
            or self.config.keep_num_layers > 0
            or len(self.evidence_blocks) > 0
        )
        norm_mod = self.get_final_norm()
        if phase == 1:
            if norm_mod is not None and train_norm_p1:
                for param in norm_mod.parameters():
                    param.requires_grad_(True)
            return

        # Phase 2
        is_peft = hasattr(self.backbone, "peft_config")
        if self.config.train_mode == "last_k_full":
            # Freeze marker_embeddings in Phase 2 so prefix layers 0..cutoff stay completely detached
            self.head.marker_embeddings.requires_grad_(False)
            layers = self.get_decoder_layers()
            k_open = (
                int(self.config.unfreeze_last_k_layers)
                if self.config.unfreeze_last_k_layers > 0
                else min(4, len(layers))
            )
            start_open = max(0, len(layers) - k_open)
            for idx in range(start_open, len(layers)):
                for param in layers[idx].parameters():
                    param.requires_grad_(True)
            if norm_mod is not None:
                for param in norm_mod.parameters():
                    param.requires_grad_(True)
        elif is_peft or self.config.train_mode == "lora":
            for name, param in self.backbone.named_parameters():
                if param is embed_weight:
                    param.requires_grad_(False)
                elif "lora_" in name:
                    param.requires_grad_(True)
            if norm_mod is not None and train_norm_p1:
                for param in norm_mod.parameters():
                    param.requires_grad_(True)
        else:
            for param in self.backbone.parameters():
                if param is embed_weight:
                    param.requires_grad_(False)
                else:
                    param.requires_grad_(True)

    def set_backbone_trainable(self, trainable: bool) -> None:
        """Toggle backbone trainability (delegates to `configure_phase_trainability`)."""
        self.configure_phase_trainability(2 if trainable else 1)

    def save_pretrained(
        self,
        save_dir: str | Path,
        *,
        tokenizer: Any | None = None,
        merge_lora: bool = False,
    ) -> None:
        """Save config, FP32 head, evidence blocks, updated backbone_norm, and backbone/adapter."""
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        head_state = {
            k: v.detach().cpu().float().contiguous() for k, v in self.head.state_dict().items()
        }
        safetensors_save_file(head_state, str(save_path / "pointer_head.safetensors"))

        if len(self.evidence_blocks) > 0:
            ev_state = {
                k: v.detach().cpu().float().contiguous()
                for k, v in self.evidence_blocks.state_dict().items()
            }
            safetensors_save_file(ev_state, str(save_path / "evidence_blocks.safetensors"))

        norm_mod = self.get_final_norm()
        should_save_norm = norm_mod is not None and (
            self.config.train_backbone_norm
            or self.config.keep_num_layers > 0
            or len(self.evidence_blocks) > 0
        )
        if should_save_norm and norm_mod is not None and not merge_lora:
            norm_state = {
                k: v.detach().cpu().float().contiguous() for k, v in norm_mod.state_dict().items()
            }
            safetensors_save_file(norm_state, str(save_path / "backbone_norm.safetensors"))

        if tokenizer is not None:
            tokenizer.save_pretrained(str(save_path))

        is_peft = hasattr(self.backbone, "peft_config")
        if is_peft and not merge_lora:
            cfg_to_save = replace(self.config, train_mode="lora")
            self.backbone.save_pretrained(str(save_path / "adapter"))
        elif is_peft and merge_lora:
            cfg_to_save = replace(self.config, train_mode="full")
            first_param = next(self.backbone.parameters(), None)
            orig_device = first_param.device if first_param is not None else torch.device("cpu")
            offload_cpu = (
                orig_device.type != "cpu"
                and not getattr(self.backbone, "hf_device_map", None)
            )
            if offload_cpu:
                synchronize_accelerator(orig_device)
                self.backbone.to("cpu")
                try:
                    bb_copy = copy.deepcopy(self.backbone)
                finally:
                    self.backbone.to(orig_device)
                merged_backbone = bb_copy.merge_and_unload()
            else:
                merged_backbone = copy.deepcopy(self.backbone).merge_and_unload()
            merged_backbone.save_pretrained(str(save_path / "backbone"))
        else:
            cfg_to_save = self.config
            self.backbone.save_pretrained(str(save_path / "backbone"))

        (save_path / "pointer_config.json").write_text(
            json.dumps(cfg_to_save.to_dict(), indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        *,
        dtype: Any = None,
        device_map: Any = None,
    ) -> PieDecisionPointerModel:
        """Load a saved PieDecisionPointerModel from a local checkpoint directory or HF Hub repo ID."""
        from transformers import AutoModel

        model_path = resolve_pointer_model_path(model_dir)
        cfg_raw = json.loads((model_path / "pointer_config.json").read_text(encoding="utf-8"))
        config = PieDecisionPointerConfig.from_dict(cfg_raw)

        num_fusion = len(config.layer_fusion_indices) if len(config.layer_fusion_indices) > 1 else 1
        head = PieDecisionPointerHead(
            hidden_size=config.hidden_size,
            proj_dim=config.proj_dim,
            residual_dim=config.residual_dim,
            num_fusion_layers=num_fusion,
            cross_option_layers=config.cross_option_layers,
            cross_option_heads=config.cross_option_heads,
            cross_option_ffn_dim=config.cross_option_ffn_dim,
            cross_option_gate_init=config.cross_option_gate_init,
            use_lm_anchor=config.use_lm_anchor,
        )
        head_state = safetensors_load_file(str(model_path / "pointer_head.safetensors"))
        head.load_state_dict(head_state)

        evidence_blocks: nn.ModuleDict | None = None
        if config.evidence_layer_indices:
            evidence_blocks = nn.ModuleDict(
                {
                    str(int(idx)): EvidenceRereadBlock(
                        hidden_size=config.hidden_size,
                        proj_dim=config.evidence_proj_dim,
                        num_heads=config.evidence_heads,
                        chunk_size=config.evidence_chunk_size,
                        gate_init=config.evidence_gate_init,
                    )
                    for idx in config.evidence_layer_indices
                }
            )
            ev_path = model_path / "evidence_blocks.safetensors"
            if ev_path.is_file():
                ev_state = safetensors_load_file(str(ev_path))
                evidence_blocks.load_state_dict(ev_state)

        backbone_dir = model_path / "backbone"
        adapter_dir = model_path / "adapter"

        load_kwargs: dict[str, Any] = {}
        if dtype is not None:
            load_kwargs["dtype"] = dtype
        if device_map is not None:
            load_kwargs["device_map"] = device_map

        backbone: nn.Module
        if backbone_dir.is_dir():
            try:
                backbone = AutoModel.from_pretrained(
                    str(backbone_dir),
                    use_kernels=False,
                    **load_kwargs,
                )
            except TypeError:
                backbone = AutoModel.from_pretrained(str(backbone_dir), **load_kwargs)
        elif adapter_dir.is_dir():
            from peft import PeftModel

            base_backbone = _load_base_text_backbone(
                config.base_model,
                dtype=dtype,
                device_map=device_map,
            )
            if config.keep_num_layers > 0:
                _prune_backbone_layers(base_backbone, config.keep_num_layers)
            backbone = PeftModel.from_pretrained(base_backbone, str(adapter_dir))
        else:
            raise FileNotFoundError(
                f"Neither 'backbone/' nor 'adapter/' directory found in {model_path}"
            )

        model = cls(
            backbone=backbone,
            config=config,
            head=head,
            evidence_blocks=evidence_blocks,
        )
        norm_path = model_path / "backbone_norm.safetensors"
        norm_mod = model.get_final_norm()
        if norm_path.is_file() and norm_mod is not None:
            norm_raw = safetensors_load_file(str(norm_path))
            current_state = norm_mod.state_dict()
            casted_norm = {
                k: v.to(device=current_state[k].device, dtype=current_state[k].dtype)
                for k, v in norm_raw.items()
                if k in current_state
            }
            norm_mod.load_state_dict(casted_norm, strict=False)
        return model

    @classmethod
    def from_base_pretrained(
        cls,
        base_model: str,
        *,
        dtype: Any = None,
        model_version: str = "2.0",
        prompt_version: str = HYBRID_POINTER_PROMPT_VERSION,
        use_lm_anchor: bool | None = None,
        train_mode: Literal["full", "lora", "last_k_full"] = "lora",
        lora_r: int = 32,
        lora_alpha: int = 64,
        proj_dim: int = 256,
        residual_dim: int = 256,
        num_fusion_layers: int = 1,
        layer_fusion_stride: int = 4,
        cross_option_layers: int = 1,
        cross_option_heads: int = 4,
        cross_option_ffn_dim: int = 0,
        cross_option_gate_init: float = 0.1,
        max_prompt_tokens: int = DEFAULT_POINTER_MAX_PROMPT_TOKENS,
        gradient_checkpointing: bool = False,
        bidirectional_full_attention: bool = False,
        keep_num_layers: int = 0,
        unfreeze_last_k_layers: int = 0,
        evidence_layer_indices: Sequence[int] = (),
        evidence_proj_dim: int = 256,
        evidence_heads: int = 4,
        evidence_chunk_size: int = 16,
        evidence_gate_init: float = 0.01,
        train_backbone_norm: bool | None = None,
    ) -> tuple[PieDecisionPointerModel, Any]:
        """Initialize a fresh PieDecisionPointerModel + tokenizer from a pretrained CausalLM."""
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(base_model)
        backbone, lm_head_weight = _load_base_text_backbone_and_lm_head(base_model, dtype=dtype)

        resolved_lm_anchor = (
            bool(use_lm_anchor)
            if use_lm_anchor is not None
            else (prompt_version == HYBRID_POINTER_PROMPT_VERSION)
        )
        hidden_size = int(backbone.config.hidden_size)
        raw_layers = getattr(backbone, "layers", None)
        orig_num_layers = (
            len(raw_layers)
            if isinstance(raw_layers, nn.ModuleList)
            else int(getattr(backbone.config, "num_hidden_layers", 1))
        )
        kept_layers = int(keep_num_layers) if int(keep_num_layers) > 0 else orig_num_layers
        if kept_layers < orig_num_layers:
            _prune_backbone_layers(backbone, kept_layers)

        fusion_indices = (
            resolve_layer_fusion_indices(
                kept_layers,
                num_fusion_layers,
                stride=layer_fusion_stride,
            )
            if int(num_fusion_layers) > 1
            else ()
        )
        ev_indices = tuple(int(i) for i in evidence_layer_indices)
        resolved_train_norm = (
            bool(train_backbone_norm)
            if train_backbone_norm is not None
            else bool(kept_layers < orig_num_layers or ev_indices or train_mode == "last_k_full")
        )

        config = PieDecisionPointerConfig(
            model_version=str(model_version),
            prompt_version=prompt_version,
            base_model=base_model,
            hidden_size=hidden_size,
            proj_dim=proj_dim,
            residual_dim=residual_dim,
            max_prompt_tokens=max_prompt_tokens,
            train_mode=train_mode,
            layer_fusion_indices=fusion_indices,
            cross_option_layers=int(cross_option_layers),
            cross_option_heads=int(cross_option_heads),
            cross_option_ffn_dim=int(cross_option_ffn_dim),
            cross_option_gate_init=float(cross_option_gate_init),
            use_lm_anchor=resolved_lm_anchor,
            bidirectional_full_attention=bool(bidirectional_full_attention),
            original_num_hidden_layers=orig_num_layers,
            keep_num_layers=int(keep_num_layers),
            unfreeze_last_k_layers=int(unfreeze_last_k_layers),
            evidence_layer_indices=ev_indices,
            evidence_proj_dim=int(evidence_proj_dim),
            evidence_heads=int(evidence_heads),
            evidence_chunk_size=int(evidence_chunk_size),
            evidence_gate_init=float(evidence_gate_init),
            train_backbone_norm=resolved_train_norm,
        )
        head = PieDecisionPointerHead(
            hidden_size=hidden_size,
            proj_dim=proj_dim,
            residual_dim=residual_dim,
            num_fusion_layers=len(fusion_indices) if len(fusion_indices) > 1 else 1,
            cross_option_layers=config.cross_option_layers,
            cross_option_heads=config.cross_option_heads,
            cross_option_ffn_dim=config.cross_option_ffn_dim,
            cross_option_gate_init=config.cross_option_gate_init,
            use_lm_anchor=config.use_lm_anchor,
        )
        if config.use_lm_anchor:
            if lm_head_weight is None:
                raise RuntimeError(
                    f"use_lm_anchor=True requires pretrained lm_head/embed weights on {base_model!r}"
                )
            letter_ids = resolve_letter_code_token_ids(tokenizer, HYBRID_LETTER_CODES)
            head.set_letter_lm_weight(lm_head_weight[letter_ids].detach().cpu().float())
        if prompt_version == POINTER_PROMPT_VERSION:
            head.init_markers_from_embeddings(backbone.get_input_embeddings(), tokenizer)

        if gradient_checkpointing:
            if hasattr(backbone, "activation_checkpointing_enable"):
                try:
                    backbone.activation_checkpointing_enable(
                        activation_checkpointing_kwargs={"use_reentrant": False}
                    )
                except TypeError:
                    backbone.activation_checkpointing_enable()
            elif hasattr(backbone, "gradient_checkpointing_enable"):
                try:
                    backbone.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False}
                    )
                except TypeError:
                    backbone.gradient_checkpointing_enable()

        if train_mode == "lora":
            from peft import LoraConfig, get_peft_model

            plan = resolve_lora_target_modules(name for name, _ in backbone.named_modules())
            lora_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=0.05,
                target_modules=plan.target_leaf_names,
                bias="none",
            )
            backbone = get_peft_model(backbone, lora_cfg)

        model = cls(backbone=backbone, config=config, head=head)
        return model, tokenizer
