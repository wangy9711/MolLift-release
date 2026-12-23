"""Equivariant readout to 3D coordinates (dit_mc EquivariantReadout analogue)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from e3nn import o3

from mollift_generator.models.so3_attention import EquivariantLayerNorm


class EquivariantReadout(nn.Module):
    """Map equivariant node features to 3D vector output (1x1o)."""

    def __init__(self, hidden_dim: int, include_pseudotensors: bool = False):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.include_pseudotensors = include_pseudotensors
        self.irreps_merged = o3.Irreps(f"{hidden_dim}x0e + {hidden_dim}x1o")
        self.irreps_out = o3.Irreps("1x1o")
        self.cond_norm = nn.LayerNorm(hidden_dim)
        self.cond_linear = nn.Linear(hidden_dim, hidden_dim * 3)
        nn.init.zeros_(self.cond_linear.weight)
        nn.init.zeros_(self.cond_linear.bias)
        self.feature_norm = EquivariantLayerNorm(self.irreps_merged)
        self.to_out = o3.Linear(self.irreps_merged, self.irreps_out)

    def _merge_parity(self, x: torch.Tensor) -> torch.Tensor:
        hd = self.hidden_dim
        scalars = x[..., :hd]
        vec_o = x[..., hd : hd + 3 * hd]
        if self.include_pseudotensors:
            vec_e = x[..., hd + 3 * hd : hd + 6 * hd]
            vec = vec_o + vec_e
        else:
            vec = vec_o
        return torch.cat([scalars, vec], dim=-1)

    def _broadcast_readout_scale(self, x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        hd = self.hidden_dim
        parts = []
        parts.append(x[..., :hd] * (1.0 + scale[..., :hd]))
        vec_scale = scale[..., hd : hd + hd]
        vec_scale = vec_scale.repeat_interleave(3, dim=-1)
        parts.append(x[..., hd:] * (1.0 + vec_scale))
        return torch.cat(parts, dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        c_graph: torch.Tensor,
        c_time: torch.Tensor,
    ) -> torch.Tensor:
        c = self.cond_norm(c_graph + c_time)
        params = F.silu(self.cond_linear(c))
        scale, shift = torch.split(params, [self.hidden_dim * 2, self.hidden_dim], dim=-1)

        y = self._merge_parity(x)
        y = self.feature_norm(y)
        y = self._broadcast_readout_scale(y, scale)
        shift_full = torch.zeros_like(y)
        shift_full[..., : shift.shape[-1]] = shift
        y = y + shift_full
        return self.to_out(y)
