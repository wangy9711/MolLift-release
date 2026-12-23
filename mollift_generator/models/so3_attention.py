"""SO(3) equivariant attention and E3 adaLN modules."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from e3nn import o3

from mollift_generator.utils.sparse_graph import (
    flat_segment_ids,
    segment_softmax,
    segment_sum,
)


def make_node_irreps(hidden_dim: int, include_pseudotensors: bool) -> o3.Irreps:
    parity_extra = f" + {hidden_dim}x1e" if include_pseudotensors else ""
    return o3.Irreps(f"{hidden_dim}x0e + {hidden_dim}x1o{parity_extra}")


class EquivariantLayerNorm(nn.Module):
    """RMS norm per irrep block without affine parameters."""

    def __init__(self, irreps: o3.Irreps, eps: float = 1e-5):
        super().__init__()
        self.irreps = o3.Irreps(irreps)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = []
        start = 0
        for mul, ir in self.irreps:
            dim = mul * ir.dim
            chunk = x[..., start : start + dim]
            norm = chunk.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
            parts.append(chunk / norm)
            start += dim
        return torch.cat(parts, dim=-1)


def _broadcast_irrep_scale(x: torch.Tensor, scale: torch.Tensor, irreps: o3.Irreps) -> torch.Tensor:
    parts = []
    start = 0
    s_start = 0
    for mul, ir in irreps:
        dim = mul * ir.dim
        chunk = x[..., start : start + dim]
        block_scale = scale[..., s_start : s_start + mul]
        if ir.dim > 1:
            block_scale = block_scale.repeat_interleave(ir.dim, dim=-1)
        parts.append(chunk * (1.0 + block_scale))
        start += dim
        s_start += mul
    return torch.cat(parts, dim=-1)


def modulate_e3_adaln(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, irreps: o3.Irreps) -> torch.Tensor:
    scale = torch.tanh(scale).clamp(-1.0, 1.0)
    scaled = _broadcast_irrep_scale(x, scale, irreps)
    shift_full = torch.zeros_like(x)
    shift_full[..., : shift.shape[-1]] = shift
    return scaled + shift_full


def broadcast_alpha_gate(alpha: torch.Tensor, x: torch.Tensor, irreps: o3.Irreps) -> torch.Tensor:
    alpha = torch.tanh(alpha).clamp(-1.0, 1.0)
    parts = []
    start = 0
    a_start = 0
    for mul, ir in irreps:
        dim = mul * ir.dim
        chunk = x[..., start : start + dim]
        gate = alpha[..., a_start : a_start + mul]
        if ir.dim > 1:
            gate = gate.repeat_interleave(ir.dim, dim=-1)
        parts.append(chunk * gate)
        start += dim
        a_start += mul
    return torch.cat(parts, dim=-1)


class E3AdaLNModulation(nn.Module):
    """Produce E3 adaLN parameters from invariant conditioning."""

    def __init__(
        self,
        hidden_dim: int,
        irreps: o3.Irreps,
        act_dense_correct: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.irreps = o3.Irreps(irreps)
        self.act_dense_correct = act_dense_correct
        n_mul = sum(mul for mul, _ in self.irreps)
        self.n_scale = n_mul
        self.n_alpha = n_mul
        out_dim = self.n_scale + self.hidden_dim + self.n_alpha
        self.linear = nn.Linear(hidden_dim, out_dim)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        with torch.no_grad():
            self.linear.bias[self.n_scale + self.hidden_dim :].fill_(1.0)

    def forward(self, c_atom: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.act_dense_correct:
            params = self.linear(F.silu(c_atom))
        else:
            params = self.linear(c_atom)
        scale, shift, alpha = torch.split(
            params,
            [self.n_scale, self.hidden_dim, self.n_alpha],
            dim=-1,
        )
        return scale, shift, alpha


class SO3SelfAttention(nn.Module):
    """Sparse equivariant attention over edge lists (e3x / dit_mc style)."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        include_pseudotensors: bool,
        edge_irreps: o3.Irreps | str,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.irreps = make_node_irreps(hidden_dim, include_pseudotensors)
        self.edge_irreps = o3.Irreps(edge_irreps)
        self.head_irreps = o3.Irreps(f"{num_heads}x0e")
        self.to_q = o3.Linear(self.irreps, self.head_irreps)
        self.tp_k = o3.FullyConnectedTensorProduct(
            self.irreps, self.edge_irreps, self.head_irreps, shared_weights=True
        )
        self.tp_v = o3.FullyConnectedTensorProduct(
            self.irreps, self.edge_irreps, self.irreps, shared_weights=True
        )
        self.out_proj = o3.Linear(self.irreps, self.irreps)
        self.bias_mlp = nn.Sequential(
            nn.Linear(hidden_dim, num_heads),
            nn.SiLU(),
            nn.Linear(num_heads, num_heads),
        )
        self.tp_chunk_size = 512

    def _edge_tensor_product(
        self,
        tp: o3.FullyConnectedTensorProduct,
        h_dst: torch.Tensor,
        edge_feat: torch.Tensor,
    ) -> torch.Tensor:
        n = h_dst.shape[0]
        if n <= self.tp_chunk_size:
            return tp(h_dst, edge_feat)
        chunks = []
        for start in range(0, n, self.tp_chunk_size):
            end = start + self.tp_chunk_size
            chunks.append(tp(h_dst[start:end], edge_feat[start:end]))
        return torch.cat(chunks, dim=0)

    def forward(
        self,
        h: torch.Tensor,
        edge_equiv: torch.Tensor,
        c_pair: torch.Tensor,
        batch_idx: torch.Tensor,
        dst: torch.Tensor,
        src: torch.Tensor,
    ) -> torch.Tensor:
        """Sparse attention over edges.

        Args:
            h: node features [B, N, D]
            edge_equiv: equivariant edge basis [E, edge_dim]
            c_pair: invariant pair bias [E, hidden_dim]
            batch_idx, dst, src: edge endpoints [E]
        """
        b, n, _ = h.shape
        num_segments = b * n
        seg = flat_segment_ids(batch_idx, dst, n)

        q = self.to_q(h)
        h_dst = h[batch_idx, dst]
        k_edge = self._edge_tensor_product(self.tp_k, h_dst, edge_equiv)
        v_edge = self._edge_tensor_product(self.tp_v, h_dst, edge_equiv)

        q_edge = q[batch_idx, dst]
        scores = q_edge * k_edge / math.sqrt(self.num_heads)
        scores = scores + self.bias_mlp(c_pair)

        attn = segment_softmax(scores, seg, num_segments)
        attn_sum = attn.sum(dim=-1, keepdim=True)
        weighted_v = attn_sum * v_edge

        out_flat = segment_sum(weighted_v, seg, num_segments)
        out = out_flat.view(b, n, self.irreps.dim)
        return self.out_proj(out)


class E3MLP(nn.Module):
    """Two-layer equivariant MLP (scalar bottleneck)."""

    def __init__(self, irreps: o3.Irreps, mlp_ratio: float = 4.0):
        super().__init__()
        mid_mul = max(1, int(sum(mul for mul, _ in irreps) * mlp_ratio))
        self.mid_irreps = o3.Irreps(f"{mid_mul}x0e")
        self.fc1 = o3.Linear(irreps, self.mid_irreps)
        self.fc2 = o3.Linear(self.mid_irreps, irreps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))
