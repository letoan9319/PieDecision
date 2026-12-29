"""Thread-safe inference backend for PieDecision v2-Pointer (`p2-v1`) models."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np
import torch

from piedecision.pointer_model import PieDecisionPointerModel
from piedecision.pointer_prompts import (
    DEFAULT_POINTER_MAX_PROMPT_TOKENS,
    POINTER_PROMPT_VERSION,
    PointerPrompt,
    collate_pointer_batch,
    encode_pointer_prompt,
)
from piedecision.serve import ScoringResult
from piedecision.systemone import plan_token_budgeted_batches


class PointerScoringBackend:
    """Thread-safe `ScoringBackend` for `PieDecisionPointerModel` using `p2-v1` or `p2-v2` prompts."""

    prompt_format: str = POINTER_PROMPT_VERSION

    def __init__(
        self,
        model: PieDecisionPointerModel,
        tokenizer: Any,
        *,
        max_prompt_tokens: int = DEFAULT_POINTER_MAX_PROMPT_TOKENS,
        batch_size: int = 16,
        max_batch_tokens: int = DEFAULT_POINTER_MAX_PROMPT_TOKENS,
        truncate_state: bool = False,
        compile_model: bool = False,
    ) -> None:
        self.model: Any = model
        self.model.eval()
        self.prompt_format = str(getattr(model.config, "prompt_version", POINTER_PROMPT_VERSION))
        self.tokenizer = tokenizer
        self.max_prompt_tokens = int(max_prompt_tokens)
        self.batch_size = int(batch_size)
        self.max_batch_tokens = int(max_batch_tokens)
        self.truncate_state = bool(truncate_state)
        self._lock = threading.Lock()

        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(tokenizer, "eos_token_id", None)
        self.pad_id = int(pad_id) if pad_id is not None else 0

        first_param = next(model.parameters(), None)
        self.device = first_param.device if first_param is not None else torch.device("cpu")

        if compile_model:
            self.model = torch.compile(self.model)

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        *,
        max_prompt_tokens: int = DEFAULT_POINTER_MAX_PROMPT_TOKENS,
        batch_size: int = 16,
        max_batch_tokens: int = DEFAULT_POINTER_MAX_PROMPT_TOKENS,
        truncate_state: bool = False,
        compile_model: bool = False,
        dtype: Any = None,
        device_map: Any = None,
    ) -> PointerScoringBackend:
        """Load a saved `PieDecisionPointerModel` and its tokenizer from `model_dir`."""
        from transformers import AutoTokenizer

        cuda_available = torch.cuda.is_available()
        resolved_dtype = dtype
        if resolved_dtype is None and cuda_available:
            resolved_dtype = (
                torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            )

        model = PieDecisionPointerModel.from_pretrained(
            model_dir,
            dtype=resolved_dtype,
            device_map=device_map,
        )
        if device_map is None and cuda_available:
            model.backbone.to("cuda")
            model.head.to(device="cuda", dtype=torch.float32)

        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        return cls(
            model=model,
            tokenizer=tokenizer,
            max_prompt_tokens=max_prompt_tokens,
            batch_size=batch_size,
            max_batch_tokens=max_batch_tokens,
            truncate_state=truncate_state,
            compile_model=compile_model,
        )

    def score_pointer_batch(self, prompts: list[PointerPrompt]) -> list[ScoringResult]:
        """Encode, token-budget pack, score in FP32, and return canonical log-probs."""
        if not prompts:
            return []

        encoded = [
            encode_pointer_prompt(
                prompt,
                self.tokenizer,
                max_prompt_tokens=self.max_prompt_tokens,
                truncate_state=self.truncate_state,
            )
            for prompt in prompts
        ]

        with self._lock:
            batches = plan_token_budgeted_batches(
                [len(ex.input_ids) for ex in encoded],
                max_batch_size=self.batch_size,
                max_batch_tokens=self.max_batch_tokens,
            )
            results: list[ScoringResult | None] = [None] * len(encoded)

            def _score_subbatch(idxs: list[int]) -> None:
                sub_encoded = [encoded[i] for i in idxs]
                collated = collate_pointer_batch(sub_encoded, pad_token_id=self.pad_id)
                try:
                    input_ids = torch.as_tensor(
                        collated["input_ids"], dtype=torch.long, device=self.device
                    )
                    attention_mask = torch.as_tensor(
                        collated["attention_mask"], dtype=torch.long, device=self.device
                    )
                    marker_types = torch.as_tensor(
                        collated["marker_types"], dtype=torch.long, device=self.device
                    )
                    opt_end_positions = torch.as_tensor(
                        collated["opt_end_positions"], dtype=torch.long, device=self.device
                    )
                    option_mask = torch.as_tensor(
                        collated["option_mask"], dtype=torch.bool, device=self.device
                    )
                    decide_positions = torch.as_tensor(
                        collated["decide_positions"], dtype=torch.long, device=self.device
                    )

                    forward_kwargs: dict[str, Any] = {}
                    if "option_code_indices" in collated:
                        forward_kwargs["option_code_indices"] = torch.as_tensor(
                            collated["option_code_indices"], dtype=torch.long, device=self.device
                        )
                    if "has_lm_anchor" in collated:
                        forward_kwargs["has_lm_anchor"] = torch.as_tensor(
                            collated["has_lm_anchor"], dtype=torch.bool, device=self.device
                        )

                    logits = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        marker_types=marker_types,
                        opt_end_positions=opt_end_positions,
                        option_mask=option_mask,
                        decide_positions=decide_positions,
                        **forward_kwargs,
                    ).float()
                    masked_logits = logits.masked_fill(~option_mask, float("-inf"))
                    logp = torch.log_softmax(masked_logits, dim=-1)

                    for row_i, orig_i in enumerate(idxs):
                        k = len(encoded[orig_i].opt_end_positions)
                        canonical_logp = (
                            logp[row_i, :k].detach().cpu().numpy().astype(np.float32)
                        )
                        results[orig_i] = ScoringResult(
                            logp_vocab=canonical_logp,
                            valid_mass=1.0,
                        )
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if len(idxs) == 1:
                        raise
                    mid = len(idxs) // 2
                    _score_subbatch(idxs[:mid])
                    _score_subbatch(idxs[mid:])

            with torch.inference_mode():
                for idxs in batches:
                    _score_subbatch(idxs)

            return [r for r in results if r is not None]

    def score_batch(self, prompts: list[Any]) -> list[ScoringResult]:
        """Score a batch of `PointerPrompt` items (delegates to `score_pointer_batch`)."""
        return self.score_pointer_batch(prompts)
