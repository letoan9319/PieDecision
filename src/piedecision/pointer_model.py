"""PieDecision v2-Pointer architecture: PieDecisionPointerHead & PieDecisionPointerModel.

Key invariants:
- No vocabulary resize and no lm_head: embed_tokens stays at native size and frozen.
- 3 learned structural marker vectors [OPT_START, OPT_END, DECIDE] are injected via inputs_embeds.
- Single type-agnostic pointer head (no question-type conditioning) with FP32 scoring math.
- Explicit right-padding gather at decide_positions and opt_end_positions.
"""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

import torch
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file
from torch import Tensor, nn

from piedecision.distill import resolve_lora_target_modules
from piedecision.pointer_prompts import (
    DEFAULT_POINTER_MAX_PROMPT_TOKENS,
    MARKER_DECIDE,
    MARKER_OPT_END,
    MARKER_OPT_START,
    POINTER_PROMPT_VERSION,
)

_MASK_LOGIT_FILL = -1e9
_MARKER_INIT_TEXTS = ("<option>", "</option>", "Decision:")


@dataclass(frozen=True)
class PieDecisionPointerConfig:
    """Serializable configuration for PieDecisionPointerModel checkpoints."""

    architecture: str = "PieDecisionPointerModel"
    prompt_version: str = POINTER_PROMPT_VERSION
    base_model: str = "Qwen/Qwen3.5-0.8B"
    hidden_size: int = 1024
    proj_dim: int = 256
    residual_dim: int = 256
    max_prompt_tokens: int = DEFAULT_POINTER_MAX_PROMPT_TOKENS
    temperature_cal: float = 1.0
    train_mode: Literal["full", "lora"] = "full"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PieDecisionPointerConfig:
        train_mode_raw = str(raw.get("train_mode", "full"))
        if train_mode_raw not in ("full", "lora"):
            raise ValueError(f"Unsupported train_mode={train_mode_raw!r}; expected 'full' or 'lora'")
        train_mode: Literal["full", "lora"] = "lora" if train_mode_raw == "lora" else "full"
        return cls(
            architecture=str(raw.get("architecture", "PieDecisionPointerModel")),
            prompt_version=str(raw.get("prompt_version", POINTER_PROMPT_VERSION)),
            base_model=str(raw.get("base_model", "Qwen/Qwen3.5-0.8B")),
            hidden_size=int(raw.get("hidden_size", 1024)),
            proj_dim=int(raw.get("proj_dim", 256)),
            residual_dim=int(raw.get("residual_dim", 256)),
            max_prompt_tokens=int(raw.get("max_prompt_tokens", DEFAULT_POINTER_MAX_PROMPT_TOKENS)),
            temperature_cal=float(raw.get("temperature_cal", 1.0)),
            train_mode=train_mode,
        )


class PieDecisionPointerHead(nn.Module):
    """Type-agnostic FP32 pointer head with zero-initialized residual MLP and 3 marker embeddings."""

    def __init__(
        self,
        hidden_size: int,
        proj_dim: int = 256,
        residual_dim: int = 256,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.proj_dim = int(proj_dim)
        self.residual_dim = int(residual_dim)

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

    def forward(
        self,
        h_decide: Tensor,
        h_options: Tensor,
        option_mask: Tensor,
    ) -> Tensor:
        """Score each option hidden state against h_decide in FP32 and mask invalid options."""
        h_d = h_decide.float()
        h_k = h_options.float()

        q = self.w_q(self.norm_q(h_d))
        k = self.w_k(self.norm_k(h_k))

        interaction = k * q.unsqueeze(1)
        dot = interaction.sum(dim=-1) / math.sqrt(self.proj_dim)
        res = self.residual_mlp(interaction).squeeze(-1)
        scale = torch.exp(self.log_scale.clamp(-2.0, 2.0))
        z = scale * (dot + res)

        return torch.where(option_mask, z, torch.full_like(z, _MASK_LOGIT_FILL))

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


def _load_base_text_backbone(
    base_model: str,
    *,
    dtype: Any = None,
    device_map: Any = None,
) -> nn.Module:
    """Load base CausalLM and extract its text-only backbone (.model), discarding lm_head."""
    from transformers import AutoModelForCausalLM

    load_kwargs: dict[str, Any] = {}
    if dtype is not None:
        load_kwargs["dtype"] = dtype
    if device_map is not None:
        load_kwargs["device_map"] = device_map

    full_lm: Any
    try:
        from transformers import Qwen3_5ForCausalLM

        try:
            full_lm = Qwen3_5ForCausalLM.from_pretrained(base_model, use_kernels=False, **load_kwargs)
        except TypeError:
            full_lm = Qwen3_5ForCausalLM.from_pretrained(base_model, **load_kwargs)
    except Exception:
        full_lm = AutoModelForCausalLM.from_pretrained(base_model, **load_kwargs)

    backbone = getattr(full_lm, "model", full_lm)
    return backbone


class PieDecisionPointerModel(nn.Module):
    """Backbone-only transformer + PieDecisionPointerHead with marker injection via inputs_embeds."""

    def __init__(
        self,
        backbone: nn.Module,
        config: PieDecisionPointerConfig,
        head: PieDecisionPointerHead | None = None,
    ) -> None:
        super().__init__()
        if hasattr(backbone, "lm_head"):
            raise ValueError(
                "PieDecisionPointerModel requires a backbone without lm_head; pass model.model instead."
            )
        self.backbone = backbone
        self.config = config
        self.head = (
            head
            if head is not None
            else PieDecisionPointerHead(
                hidden_size=config.hidden_size,
                proj_dim=config.proj_dim,
                residual_dim=config.residual_dim,
            )
        )
        # Align pointer head onto the backbone's device while preserving FP32 precision.
        backbone_param = next(self.backbone.parameters(), None)
        if backbone_param is not None:
            self.head.to(device=backbone_param.device, dtype=torch.float32)

        # Always keep native vocabulary embeddings frozen.
        self.get_embed_tokens().weight.requires_grad_(False)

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

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        marker_types: Tensor,
        opt_end_positions: Tensor,
        option_mask: Tensor,
        decide_positions: Tensor,
    ) -> Tensor:
        """Run backbone with marker-injected inputs_embeds and score gathered option/decide states."""
        embed_tokens = self.get_embed_tokens()
        base_embeds = embed_tokens(input_ids)

        markers = self.head.marker_embeddings.to(
            dtype=base_embeds.dtype,
            device=base_embeds.device,
        )
        inputs_embeds = base_embeds
        for marker_id, marker_idx in (
            (MARKER_OPT_START, 0),
            (MARKER_OPT_END, 1),
            (MARKER_DECIDE, 2),
        ):
            mask = (marker_types == marker_id).unsqueeze(-1)
            inputs_embeds = torch.where(mask, markers[marker_idx], inputs_embeds)

        if self.training and not inputs_embeds.requires_grad:
            inputs_embeds = inputs_embeds.requires_grad_(True)

        out = self.backbone(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            use_cache=False,
        )
        hidden = out.last_hidden_state
        bsz_idx = torch.arange(hidden.shape[0], device=hidden.device)
        h_d = hidden[bsz_idx, decide_positions]
        h_k = hidden[bsz_idx.unsqueeze(1), opt_end_positions]
        return self.head(h_d, h_k, option_mask)

    def set_backbone_trainable(self, trainable: bool) -> None:
        """Toggle backbone trainability while always keeping embed_tokens frozen and head trainable."""
        embed_weight = self.get_embed_tokens().weight
        embed_weight.requires_grad_(False)

        for param in self.head.parameters():
            param.requires_grad_(True)

        is_peft = hasattr(self.backbone, "peft_config")
        if is_peft:
            for name, param in self.backbone.named_parameters():
                if param is embed_weight:
                    param.requires_grad_(False)
                elif "lora_" in name:
                    param.requires_grad_(trainable)
                else:
                    param.requires_grad_(False)
        else:
            for param in self.backbone.parameters():
                if param is embed_weight:
                    param.requires_grad_(False)
                else:
                    param.requires_grad_(trainable)

    def save_pretrained(
        self,
        save_dir: str | Path,
        *,
        tokenizer: Any | None = None,
        merge_lora: bool = False,
    ) -> None:
        """Save pointer_config.json, FP32 pointer_head.safetensors, optional tokenizer, and backbone/adapter."""
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        head_state = {
            k: v.detach().cpu().float().contiguous() for k, v in self.head.state_dict().items()
        }
        safetensors_save_file(head_state, str(save_path / "pointer_head.safetensors"))

        if tokenizer is not None:
            tokenizer.save_pretrained(str(save_path))

        is_peft = hasattr(self.backbone, "peft_config")
        if is_peft and not merge_lora:
            cfg_to_save = replace(self.config, train_mode="lora")
            self.backbone.save_pretrained(str(save_path / "adapter"))
        elif is_peft and merge_lora:
            cfg_to_save = replace(self.config, train_mode="full")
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
        """Load a saved PieDecisionPointerModel from a backbone/ or adapter/ checkpoint directory."""
        from transformers import AutoModel

        model_path = Path(model_dir)
        cfg_raw = json.loads((model_path / "pointer_config.json").read_text(encoding="utf-8"))
        config = PieDecisionPointerConfig.from_dict(cfg_raw)

        head = PieDecisionPointerHead(
            hidden_size=config.hidden_size,
            proj_dim=config.proj_dim,
            residual_dim=config.residual_dim,
        )
        head_state = safetensors_load_file(str(model_path / "pointer_head.safetensors"))
        head.load_state_dict(head_state)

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
            backbone = PeftModel.from_pretrained(base_backbone, str(adapter_dir))
        else:
            raise FileNotFoundError(
                f"Neither 'backbone/' nor 'adapter/' directory found in {model_path}"
            )

        return cls(backbone=backbone, config=config, head=head)

    @classmethod
    def from_base_pretrained(
        cls,
        base_model: str,
        *,
        dtype: Any = None,
        train_mode: Literal["full", "lora"] = "full",
        lora_r: int = 64,
        lora_alpha: int = 128,
        proj_dim: int = 256,
        residual_dim: int = 256,
        max_prompt_tokens: int = DEFAULT_POINTER_MAX_PROMPT_TOKENS,
        gradient_checkpointing: bool = False,
    ) -> tuple[PieDecisionPointerModel, Any]:
        """Initialize a fresh PieDecisionPointerModel + tokenizer from a pretrained CausalLM."""
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(base_model)
        backbone = _load_base_text_backbone(base_model, dtype=dtype)

        hidden_size = int(backbone.config.hidden_size)
        config = PieDecisionPointerConfig(
            base_model=base_model,
            hidden_size=hidden_size,
            proj_dim=proj_dim,
            residual_dim=residual_dim,
            max_prompt_tokens=max_prompt_tokens,
            train_mode=train_mode,
        )
        head = PieDecisionPointerHead(
            hidden_size=hidden_size,
            proj_dim=proj_dim,
            residual_dim=residual_dim,
        )
        head.init_markers_from_embeddings(backbone.get_input_embeddings(), tokenizer)

        if gradient_checkpointing and hasattr(backbone, "gradient_checkpointing_enable"):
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
