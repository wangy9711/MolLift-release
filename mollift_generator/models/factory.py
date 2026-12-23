"""Model factory for APE, RPE, and SO3 variants."""

from __future__ import annotations

import torch.nn as nn

from mollift_generator.models.dit2d import Mol2D3DFlow


def build_model(cfg: dict, atom_feature_dim: int, bond_feature_dim: int) -> nn.Module:
    mcfg = cfg["model"]
    model_type = mcfg.get("model_type", "ape")
    common = dict(
        hidden_dim=mcfg["hidden_dim"],
        num_layers=mcfg["num_layers"],
        num_heads=mcfg["num_heads"],
        num_atom_types=mcfg["num_atom_types"],
        atom_feature_dim=atom_feature_dim,
        bond_feature_dim=bond_feature_dim,
        max_hop=cfg["data"]["max_hop"],
        use_2d_condition=mcfg.get("use_2d_condition", True),
    )
    if model_type not in {"ape", "rpe", "so3"}:
        raise ValueError(f"Unknown generator architecture: {model_type}")
    if model_type == "so3":
        try:
            from mollift_generator.models.dit_so3 import Mol2D3DFlowSO3
        except ImportError as exc:
            raise ValueError("The SO(3) checkpoint needs the optional [so3] dependencies") from exc
        return Mol2D3DFlowSO3(
            **common,
            max_degree=mcfg.get("max_degree", 1),
            num_radial_basis=mcfg.get("num_radial_basis", 64),
            embed_shortest_hops=mcfg.get("embed_shortest_hops", True),
            include_pseudotensors=mcfg.get("include_pseudotensors", True),
            scale_spherical_basis_with_shortest_hops=mcfg.get(
                "scale_spherical_basis_with_shortest_hops", True
            ),
            act_dense_correct=mcfg.get("act_dense_correct", True),
            gradient_checkpointing=mcfg.get("gradient_checkpointing", False),
        )

    embed_shortest_hops = mcfg.get("embed_shortest_hops", True)
    embed_distances = mcfg.get("embed_distances", model_type == "rpe")
    use_absolute_pos_embed = mcfg.get("use_absolute_pos_embed", model_type != "rpe")
    relative_embedding = embed_distances or embed_shortest_hops

    return Mol2D3DFlow(
        **common,
        use_absolute_pos_embed=use_absolute_pos_embed,
        embed_distances=embed_distances,
        embed_shortest_hops=embed_shortest_hops,
        radial_basis_bool=mcfg.get("radial_basis_bool", False),
        num_radial_basis=mcfg.get("num_radial_basis", 8),
        use_pair_modulation=relative_embedding,
        act_dense_correct=mcfg.get("act_dense_correct", True),
        use_chirality=mcfg.get("use_chirality", False),
    )
