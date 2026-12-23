"""Spherical edge embedding via e3nn (dit_mc RadialSphericalEdgeEmbedding analogue)."""

from __future__ import annotations

import torch
import torch.nn as nn
from e3nn import o3

from mollift_generator.models.edge_embed import HOP_NUM_EMBEDDINGS
from mollift_generator.models.radial_basis import reciprocal_bernstein


def make_edge_irreps(num_radial_basis: int, max_degree: int = 1) -> o3.Irreps:
    """Equivariant irreps for radial x spherical-harmonics edge basis."""
    parts = []
    for _ in range(max_degree + 1):
        l = len(parts)
        ir = "e" if l % 2 == 0 else "o"
        parts.append(f"{num_radial_basis}x{l}{ir}")
    return o3.Irreps(" + ".join(parts))


class SphericalEdgeEmbed(nn.Module):
    """SO(3)-aware edge features from displacement vectors."""

    def __init__(
        self,
        hidden_dim: int,
        max_degree: int = 1,
        num_radial_basis: int = 64,
        embed_shortest_hops: bool = True,
        scale_spherical_basis_with_shortest_hops: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_degree = max_degree
        self.num_radial_basis = num_radial_basis
        self.embed_shortest_hops = embed_shortest_hops
        self.scale_spherical_basis_with_shortest_hops = scale_spherical_basis_with_shortest_hops
        self.degrees = list(range(max_degree + 1))
        self.deg_dims = [2 * l + 1 for l in self.degrees]
        self.edge_irreps = make_edge_irreps(num_radial_basis, max_degree)
        invariant_dim = num_radial_basis * self.deg_dims[0]
        self.basis_to_hidden = nn.Sequential(
            nn.Linear(invariant_dim, hidden_dim, bias=False),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim, bias=False),
        )
        if embed_shortest_hops:
            hop_feat = num_radial_basis * (max_degree + 1) if scale_spherical_basis_with_shortest_hops else hidden_dim
            self.hop_embed = nn.Embedding(HOP_NUM_EMBEDDINGS, hop_feat)
            self.hop_mlp = nn.Sequential(
                nn.Linear(hop_feat, hop_feat, bias=False),
                nn.SiLU(),
                nn.Linear(hop_feat, hop_feat, bias=False),
            )
            nn.init.zeros_(self.hop_mlp[-1].weight)

    def _spherical_radial_basis(
        self,
        dist: torch.Tensor,
        direction: torch.Tensor,
        scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Per-degree radial x spherical basis, layout matches `edge_irreps`."""
        radial = reciprocal_bernstein(dist, self.num_radial_basis)
        sh = o3.spherical_harmonics(self.degrees, direction, normalize=True)
        blocks = []
        offset = 0
        for deg_idx, deg_dim in enumerate(self.deg_dims):
            sh_block = sh[..., offset : offset + deg_dim]
            offset += deg_dim
            block = radial.unsqueeze(-1) * sh_block.unsqueeze(-2)
            if scale is not None:
                block = (1.0 + scale[..., deg_idx, :].unsqueeze(-1)) * block
            blocks.append(block.reshape(*dist.shape, self.num_radial_basis * deg_dim))
        return torch.cat(blocks, dim=-1)

    def forward_sparse(
        self,
        x_t: torch.Tensor,
        shortest_path: torch.Tensor,
        batch_idx: torch.Tensor,
        dst: torch.Tensor,
        src: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return sparse equivariant edge features and scalar pair bias [E, *]."""
        disp = x_t[batch_idx, src] - x_t[batch_idx, dst]
        dist = disp.norm(dim=-1).clamp_min(1e-4)
        direction = disp / dist.unsqueeze(-1)

        hop_scale = None
        hop_add = None
        if self.embed_shortest_hops:
            hops = shortest_path[batch_idx, dst, src].clamp(0, self.hop_embed.num_embeddings - 1)
            hop_raw = self.hop_mlp(self.hop_embed(hops))
            if self.scale_spherical_basis_with_shortest_hops:
                hop_scale = torch.tanh(hop_raw).clamp(-1.0, 1.0).reshape(
                    hop_raw.shape[0],
                    self.max_degree + 1,
                    self.num_radial_basis,
                )
            else:
                hop_add = hop_raw

        flat = self._spherical_radial_basis(dist, direction, scale=hop_scale)
        invariant_flat = flat[..., : self.num_radial_basis * self.deg_dims[0]]
        c_pair = self.basis_to_hidden(invariant_flat)
        if hop_add is not None:
            c_pair = c_pair + hop_add
        flat = torch.nan_to_num(flat, nan=0.0, posinf=0.0, neginf=0.0)
        c_pair = torch.nan_to_num(c_pair, nan=0.0, posinf=0.0, neginf=0.0)
        return flat, c_pair

    def forward(
        self,
        x_t: torch.Tensor,
        shortest_path: torch.Tensor,
        pair_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return dense equivariant edge features (for tests / reference)."""
        disp = x_t.unsqueeze(1) - x_t.unsqueeze(2)
        dist = disp.norm(dim=-1).clamp_min(1e-4)
        direction = disp / dist.unsqueeze(-1)

        hop_scale = None
        hop_add = None
        if self.embed_shortest_hops:
            hops = shortest_path.clamp(0, self.hop_embed.num_embeddings - 1)
            hop_raw = self.hop_mlp(self.hop_embed(hops))
            if self.scale_spherical_basis_with_shortest_hops:
                hop_scale = torch.tanh(hop_raw).clamp(-1.0, 1.0).reshape(
                    *hop_raw.shape[:-1],
                    self.max_degree + 1,
                    self.num_radial_basis,
                )
            else:
                hop_add = hop_raw

        flat = self._spherical_radial_basis(dist, direction, scale=hop_scale)
        edge_equiv = flat * pair_mask.unsqueeze(-1).to(flat.dtype)
        invariant_flat = flat[..., : self.num_radial_basis * self.deg_dims[0]]
        c_pair = self.basis_to_hidden(invariant_flat)
        if hop_add is not None:
            c_pair = c_pair + hop_add
        c_pair = c_pair * pair_mask.unsqueeze(-1).to(c_pair.dtype)
        edge_equiv = torch.nan_to_num(edge_equiv, nan=0.0, posinf=0.0, neginf=0.0)
        c_pair = torch.nan_to_num(c_pair, nan=0.0, posinf=0.0, neginf=0.0)
        return edge_equiv, c_pair
