"""Intermediate evidence-rereading cross-attention block for PieDecision 2.1.

Inserts after an upper-middle full-attention layer (e.g. layer 16/24 on Qwen3.5-2B or
layer 24/32 on Qwen3.5-4B/9B) so each option endpoint (`OPT_END`) and the `[DECIDE]`
query can directly re-read pooled chunks of the preceding `<state_json>` span before
the final four decoder layers.

Key engineering invariants (P0-03 & P1-01):
- Zero GPU->CPU host synchronization (`.item()` / `.all()`) during normal forward calls;
  span validation and `num_chunks` calculation run on CPU during batch collation.
- `encode_state_memory` and `query_memory` are separated so multi-question requests
  sharing one `state` prefix can reuse `(k_mem, v_mem)` without recomputing chunk pooling.
- Explicit NaN safety for empty-state rows (`state_start == state_end`) and static-bucket
  dummy rows via unmasked slot 0 inside SDPA followed by zero-masking the residual update.
- Role-aware query embeddings (`role_option`, `role_decide`, zero-initialized) and a
  zero-equivalent bounded scalar gate (`tanh(gate_reread)`, named with `"gate"` so AdamW
  automatically exempts it from weight decay).
- Functional `scatter_add` during autograd training, optional in-place `scatter_add_`
  under `torch.inference_mode()` to avoid allocating a full `[B, T, H]` buffer.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn.functional import scaled_dot_product_attention as sdpa


def resolve_default_evidence_layer_index(
    num_original_layers: int,
    *,
    keep_num_layers: int | None = None,
    post_block_layers: int = 4,
) -> int:
    """Return 0-based decoder layer index after which to insert one `EvidenceRereadBlock`.

    Examples (with default `post_block_layers=4`, matching Qwen3.5 3:1 full-attention stride):
    - 2B (`L=24`): `keep=20 (L-4)` -> index `15` (1-based layer 16, full_attention)
    - 2B (`L=24`): `keep=16 (L-8)` -> index `11` (1-based layer 12, full_attention)
    - 2B (`L=24`): `keep=24 (L)`   -> index `15` (1-based layer 16, L-8 control B)
    - 4B/9B (`L=32`): `keep=28 (L-4)` -> index `23` (1-based layer 24, full_attention)
    """
    orig = int(num_original_layers)
    kept = int(keep_num_layers) if keep_num_layers and keep_num_layers > 0 else orig
    if orig < 2:
        raise ValueError(f"num_original_layers must be >= 2, got {orig}")
    if not (1 <= kept <= orig):
        raise ValueError(f"keep_num_layers={kept} out of [1, {orig}]")
    if kept < orig:
        idx = kept - int(post_block_layers) - 1
    else:
        idx = orig - 2 * int(post_block_layers) - 1
    return max(0, min(kept - 1, idx))


@dataclass(frozen=True)
class EvidenceStateMemory:
    """Precomputed pooled state K/V memory reusable across multiple questions on the same state."""

    k_mem: Tensor
    v_mem: Tensor
    safe_mask: Tensor
    has_state: Tensor


class EvidenceRereadBlock(nn.Module):
    """Gated multi-head cross-attention from `[OPT_END_0..K-1, DECIDE]` into pooled `state` chunks."""

    def __init__(
        self,
        hidden_size: int,
        proj_dim: int = 256,
        num_heads: int = 4,
        chunk_size: int = 16,
        *,
        gate_init: float = 0.01,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.proj_dim = int(proj_dim)
        self.num_heads = int(num_heads)
        self.chunk_size = int(chunk_size)
        if self.proj_dim % self.num_heads != 0:
            raise ValueError(
                f"proj_dim ({self.proj_dim}) must be divisible by num_heads ({self.num_heads})"
            )
        if self.chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {self.chunk_size}")
        self.head_dim = self.proj_dim // self.num_heads

        self.q = nn.Linear(self.hidden_size, self.proj_dim, bias=False)
        self.k = nn.Linear(self.hidden_size, self.proj_dim, bias=False)
        self.v = nn.Linear(self.hidden_size, self.proj_dim, bias=False)
        self.out = nn.Linear(self.proj_dim, self.hidden_size, bias=False)
        self.norm = nn.RMSNorm(self.hidden_size, eps=eps)
        self.role_option = nn.Parameter(torch.zeros(1, 1, self.proj_dim))
        self.role_decide = nn.Parameter(torch.zeros(1, 1, self.proj_dim))
        self.gate_reread = nn.Parameter(torch.tensor(float(gate_init)))

    def _split_heads(self, tensor: Tensor) -> Tensor:
        bsz = tensor.size(0)
        return tensor.view(bsz, -1, self.num_heads, self.head_dim).transpose(1, 2)

    def encode_state_memory(
        self,
        x: Tensor,
        state_spans: Tensor,
        num_chunks: int,
        *,
        debug_asserts: bool = False,
    ) -> EvidenceStateMemory:
        """Mean-pool `[state_start, state_end)` in chunks of `chunk_size` and project K/V."""
        bsz, seq_len, hidden = x.shape
        m = max(1, int(num_chunks))
        start = state_spans[:, 0]
        end = state_spans[:, 1]
        if debug_asserts and not bool(((start >= 0) & (end <= seq_len) & (end >= start)).all()):
            raise ValueError("Invalid state_spans bounds inside EvidenceRereadBlock")

        work_dtype = self.q.weight.dtype
        has_state = end > start
        offsets = torch.arange(m * self.chunk_size, device=x.device).unsqueeze(0)
        raw_pos = start.unsqueeze(1) + offsets
        ok = ((raw_pos >= start.unsqueeze(1)) & (raw_pos < end.unsqueeze(1))).view(
            bsz, m, self.chunk_size
        )

        b_idx = torch.arange(bsz, device=x.device).unsqueeze(1)
        chunks = x[b_idx, raw_pos.clamp(0, seq_len - 1)].to(work_dtype).view(
            bsz, m, self.chunk_size, hidden
        )
        ok_f = ok.to(work_dtype)
        denom = ok_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        pool = (chunks * ok_f.unsqueeze(-1)).sum(dim=2) / denom
        normed_pool = self.norm(pool)

        # Keep chunk 0 unmasked inside SDPA so empty-state / dummy rows never hit 0/0 -> NaN.
        safe_mask = ok.any(dim=-1).clone()
        safe_mask[:, 0] = True
        return EvidenceStateMemory(
            k_mem=self._split_heads(self.k(normed_pool)),
            v_mem=self._split_heads(self.v(normed_pool)),
            safe_mask=safe_mask,
            has_state=has_state,
        )

    def query_memory(
        self,
        x: Tensor,
        marker_positions: Tensor,
        valid_mask: Tensor,
        memory: EvidenceStateMemory,
        *,
        inplace_if_inference: bool = True,
    ) -> Tensor:
        """Cross-attend `[opt_0..opt_{K-1}, decide]` over `memory` and add gated residual into `x`."""
        bsz, seq_len, hidden = x.shape
        num_queries = marker_positions.size(1)
        work_dtype = self.q.weight.dtype

        b_idx = torch.arange(bsz, device=x.device).unsqueeze(1)
        safe_marker = marker_positions.clamp(0, seq_len - 1)
        q_in = x[b_idx, safe_marker].to(work_dtype)
        q_proj = self.q(self.norm(q_in))

        if num_queries > 1:
            roles = torch.cat(
                [
                    self.role_option.expand(bsz, num_queries - 1, -1),
                    self.role_decide.expand(bsz, 1, -1),
                ],
                dim=1,
            )
        else:
            roles = self.role_decide.expand(bsz, 1, -1)

        z = sdpa(
            self._split_heads(q_proj + roles),
            memory.k_mem,
            memory.v_mem,
            attn_mask=memory.safe_mask[:, None, None, :],
        )
        active = (valid_mask & memory.has_state.unsqueeze(1)).unsqueeze(-1).to(work_dtype)
        update = (
            self.out(z.transpose(1, 2).reshape(bsz, num_queries, self.proj_dim))
            * self.gate_reread.tanh().to(work_dtype)
            * active
        ).to(x.dtype)

        scatter_index = safe_marker.unsqueeze(-1).expand(-1, -1, hidden)
        if inplace_if_inference and not torch.is_grad_enabled():
            return x.scatter_add_(1, scatter_index, update)
        return x.scatter_add(1, scatter_index, update)

    def forward(
        self,
        x: Tensor,
        state_spans: Tensor,
        marker_positions: Tensor,
        valid_mask: Tensor,
        num_chunks: int,
        *,
        debug_asserts: bool = False,
        inplace_if_inference: bool = True,
    ) -> Tensor:
        """Encode state memory and update query positions in a single pass."""
        if debug_asserts and not bool(
            ((marker_positions >= state_spans[:, 1].unsqueeze(1)) | (~valid_mask)).all()
        ):
            raise ValueError("Query marker precedes state_end inside EvidenceRereadBlock")
        memory = self.encode_state_memory(
            x, state_spans, num_chunks=num_chunks, debug_asserts=debug_asserts
        )
        return self.query_memory(
            x,
            marker_positions,
            valid_mask,
            memory,
            inplace_if_inference=inplace_if_inference,
        )

    def get_diagnostics(self) -> dict[str, float]:
        """Return lightweight scalar diagnostics for logging."""
        g_val = float(self.gate_reread.detach().float().item())
        return {
            "gate_reread": round(g_val, 6),
            "tanh_gate_reread": round(float(torch.tanh(self.gate_reread.detach().float()).item()), 6),
            "chunk_size": float(self.chunk_size),
        }
