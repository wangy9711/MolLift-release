"""SO(3) DiT block with equivariant self-attention and E3 adaLN."""

from __future__ import annotations

import torch
import torch.nn as nn
from e3nn import o3

from mollift_generator.models.so3_attention import (
    E3MLP,
    E3AdaLNModulation,
    EquivariantLayerNorm,
    SO3SelfAttention,
    broadcast_alpha_gate,
    make_node_irreps,
    modulate_e3_adaln,
)


class SO3DiTBlock(nn.Module):
    """Equivariant DiT block aligned with dit_mc SO3DiTLayer."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        max_degree: int = 1,
        include_pseudotensors: bool = True,
        mlp_ratio: float = 4.0,
        act_dense_correct: bool = True,
        edge_irreps: o3.Irreps | str | None = None,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_degree = max_degree
        self.include_pseudotensors = include_pseudotensors
        self.irreps = make_node_irreps(hidden_dim, include_pseudotensors)
        self.norm1 = EquivariantLayerNorm(self.irreps)
        self.norm2 = EquivariantLayerNorm(self.irreps)
        self.adaln1 = E3AdaLNModulation(hidden_dim, self.irreps, act_dense_correct=act_dense_correct)
        self.adaln2 = E3AdaLNModulation(hidden_dim, self.irreps, act_dense_correct=act_dense_correct)
        if edge_irreps is None:
            edge_irreps = o3.Irreps("64x0e + 64x1o")
        self.attn = SO3SelfAttention(hidden_dim, num_heads, include_pseudotensors, edge_irreps)
        self.mlp = E3MLP(self.irreps, mlp_ratio=mlp_ratio)

    def forward(
        self,
        h: torch.Tensor,
        c_atom: torch.Tensor,
        edge_equiv: torch.Tensor,
        c_pair: torch.Tensor,
        batch_idx: torch.Tensor,
        dst: torch.Tensor,
        src: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> torch.Tensor:
        scale1, shift1, alpha1 = self.adaln1(c_atom)
        h_attn = modulate_e3_adaln(self.norm1(h), shift1, scale1, self.irreps)
        h = h + broadcast_alpha_gate(
            alpha1,
            self.attn(h_attn, edge_equiv, c_pair, batch_idx, dst, src),
            self.irreps,
        )

        scale2, shift2, alpha2 = self.adaln2(c_atom)
        h_mlp = modulate_e3_adaln(self.norm2(h), shift2, scale2, self.irreps)
        h = h + broadcast_alpha_gate(alpha2, self.mlp(h_mlp), self.irreps)
        return h * node_mask.unsqueeze(-1).to(h.dtype)
