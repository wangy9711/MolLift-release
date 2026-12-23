"""SO(3) equivariant Mol2D3DFlow model."""

from __future__ import annotations

import torch
import torch.nn as nn
from e3nn import o3
from torch.utils.checkpoint import checkpoint

from mollift_generator.models.equivariant_readout import EquivariantReadout
from mollift_generator.models.graph_encoder import GraphEncoder
from mollift_generator.models.projection_encoder import ProjectionEncoder
from mollift_generator.models.so3_transformer_block import SO3DiTBlock
from mollift_generator.models.spherical_edge_embed import SphericalEdgeEmbed
from mollift_generator.models.time_embedding import TimeEmbedding
from mollift_generator.utils.sparse_graph import (
    bond_mask_to_edge_index,
    pair_mask_to_edge_index,
)
from mollift_generator.utils.tensor_utils import center_coords


class Mol2D3DFlowSO3(nn.Module):
    """SO(3) equivariant conditional flow matching with 2D projection conditioning."""

    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        num_atom_types: int = 100,
        atom_feature_dim: int = 52,
        bond_feature_dim: int = 6,
        max_hop: int = 8,
        max_degree: int = 1,
        num_radial_basis: int = 64,
        use_2d_condition: bool = True,
        embed_shortest_hops: bool = True,
        include_pseudotensors: bool = True,
        scale_spherical_basis_with_shortest_hops: bool = True,
        act_dense_correct: bool = True,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_2d_condition = use_2d_condition
        self.gradient_checkpointing = gradient_checkpointing
        parity_extra = f" + {hidden_dim}x1e" if include_pseudotensors else ""
        self.irreps = o3.Irreps(f"{hidden_dim}x0e + {hidden_dim}x1o{parity_extra}")

        self.atom_embed = nn.Embedding(num_atom_types, hidden_dim)
        self.time_embed = TimeEmbedding(hidden_dim)
        self.graph_encoder = GraphEncoder(atom_feature_dim, bond_feature_dim, hidden_dim)
        # The scalar projection encoder stays rotation-invariant so it cannot leak
        # (unusable) orientation info; absolute orientation flows only through the
        # equivariant ``proj_vec_embed`` below.
        self.projection_encoder = ProjectionEncoder(hidden_dim, invariant_only=True)
        # Lift the 2D projection to the genuine 3D vector [x, y, 0] and embed it
        # into the equivariant 1o node channel. This is the only path by which the
        # SO(3)-equivariant readout can orient its output to match the projection:
        # it is equivariant under a joint rotation of the structure and the lifted
        # projection, so the symmetry breaking comes from the data (projections
        # pinned to the z=0 plane), not the model.
        self.proj_vec_embed = o3.Linear(o3.Irreps("1x1o"), o3.Irreps(f"{hidden_dim}x1o"))
        self.edge_embed = SphericalEdgeEmbed(
            hidden_dim,
            max_degree=max_degree,
            num_radial_basis=num_radial_basis,
            embed_shortest_hops=embed_shortest_hops,
            scale_spherical_basis_with_shortest_hops=scale_spherical_basis_with_shortest_hops,
        )
        self.cond_norm = nn.LayerNorm(hidden_dim)
        self.blocks = nn.ModuleList(
            [
                SO3DiTBlock(
                    hidden_dim,
                    num_heads,
                    max_degree=max_degree,
                    include_pseudotensors=include_pseudotensors,
                    act_dense_correct=act_dense_correct,
                    edge_irreps=self.edge_embed.edge_irreps,
                )
                for _ in range(num_layers)
            ]
        )
        self.readout = EquivariantReadout(
            hidden_dim,
            include_pseudotensors=include_pseudotensors,
        )

    def _run_block(
        self,
        block: SO3DiTBlock,
        h: torch.Tensor,
        c_atom: torch.Tensor,
        edge_equiv: torch.Tensor,
        c_pair: torch.Tensor,
        batch_idx: torch.Tensor,
        dst: torch.Tensor,
        src: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.gradient_checkpointing and self.training:
            return checkpoint(
                block,
                h,
                c_atom,
                edge_equiv,
                c_pair,
                batch_idx,
                dst,
                src,
                node_mask,
                use_reentrant=False,
            )
        return block(h, c_atom, edge_equiv, c_pair, batch_idx, dst, src, node_mask)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        atom_types: torch.Tensor,
        atom_features: torch.Tensor,
        bond_features_dense: torch.Tensor,
        shortest_path: torch.Tensor,
        pos_2d: torch.Tensor,
        node_mask: torch.Tensor,
        pair_mask: torch.Tensor,
        proj_mask: torch.Tensor | None = None,
        chirality_feat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bond_batch, bond_dst, bond_src = bond_mask_to_edge_index(
            bond_features_dense, node_mask, exclude_self=True
        )
        c_graph_atom = self.graph_encoder.forward_sparse(
            atom_features,
            bond_features_dense,
            node_mask,
            bond_batch,
            bond_dst,
            bond_src,
        )

        attn_batch, attn_dst, attn_src = pair_mask_to_edge_index(pair_mask, exclude_self=True)
        if self.use_2d_condition:
            c_2d_atom, c_2d_pair = self.projection_encoder.forward_sparse(
                pos_2d,
                node_mask,
                attn_batch,
                attn_dst,
                attn_src,
                proj_mask=proj_mask,
            )
        else:
            c_2d_atom = torch.zeros_like(c_graph_atom)
            c_2d_pair = torch.zeros(
                attn_batch.shape[0],
                self.hidden_dim,
                device=x_t.device,
                dtype=x_t.dtype,
            )

        c_time = self.time_embed(t)
        if c_time.ndim == 1:
            c_time = c_time.unsqueeze(0)
        c_time = c_time.unsqueeze(1)
        c_atom = self.cond_norm(c_time + c_graph_atom + c_2d_atom)
        edge_equiv, c_pair_scalar = self.edge_embed.forward_sparse(
            x_t, shortest_path, attn_batch, attn_dst, attn_src
        )
        c_pair = c_pair_scalar + c_2d_pair

        scalars = self.atom_embed(atom_types.clamp(min=0, max=self.atom_embed.num_embeddings - 1))
        h = torch.zeros(
            *scalars.shape[:-1],
            self.irreps.dim,
            device=scalars.device,
            dtype=scalars.dtype,
        )
        h[..., : self.hidden_dim] = scalars
        h = h * node_mask.unsqueeze(-1).to(h.dtype)

        if self.use_2d_condition:
            if proj_mask is None:
                obs = node_mask
            else:
                obs = proj_mask & node_mask
            obs_f = obs.unsqueeze(-1).to(x_t.dtype)
            # Lift the observed 2D projection to the 3D vector [x, y, 0].
            zeros_z = torch.zeros_like(pos_2d[..., :1])
            p_lift = torch.cat([pos_2d[..., :2], zeros_z], dim=-1) * obs_f
            # Cartesian -> e3nn 1o basis (same convention as the edge embedding,
            # which builds its equivariant basis via o3.spherical_harmonics).
            sh1 = o3.spherical_harmonics(1, p_lift, normalize=False)
            vec_inj = self.proj_vec_embed(sh1)
            hd = self.hidden_dim
            inj = torch.zeros_like(h)
            inj[..., hd : hd + 3 * hd] = vec_inj
            h = (h + inj) * node_mask.unsqueeze(-1).to(h.dtype)

        for block in self.blocks:
            h = self._run_block(
                block,
                h,
                c_atom,
                edge_equiv,
                c_pair,
                attn_batch,
                attn_dst,
                attn_src,
                node_mask,
            )

        x1_hat = self.readout(h, c_graph_atom, c_time)
        x1_hat = center_coords(x1_hat, node_mask)
        return x1_hat
