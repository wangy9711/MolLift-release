"""Public entry point: solve_3d."""

from __future__ import annotations

from typing import List, Optional, Union

import numpy as np
from rdkit import Chem

from mollift_solver.initialize import _resolve_reproj_mask, generate_initial_coords
from mollift_solver.optimize import optimize_multi_start
from mollift_solver.projection import Plane2DFrame
from mollift_solver.topology import (
    build_topology,
    validate_coords_2d,
    validate_coords_2d_partial,
)
from mollift_solver.types import SolveConfig, SolveResult


def solve_3d(
    smiles: str,
    coords_2d: np.ndarray,
    coords_3d_init: Optional[Union[np.ndarray, List[np.ndarray]]] = None,
    config: Optional[SolveConfig] = None,
    coords_2d_mask: Optional[np.ndarray] = None,
    mol: Optional[Chem.Mol] = None,
) -> SolveResult:
    """
    Recover 3D coordinates from SMILES topology + observed 2D positions.

    Parameters
    ----------
    smiles : str
        SMILES string; atom order follows RDKit MolFromSmiles.
    coords_2d : (N, 2) array
        Observed 2D coordinates; row i matches atom index i.
        Unobserved rows may be NaN when using partial observations.
    coords_3d_init : optional (N, 3) or list of (N, 3)
        Initial guesses, including a (K, N, 3) array. By default their input frame is preserved.
        For graph-only external conformers, set config.align_starts=True.
    config : SolveConfig, optional
        Optimization hyperparameters.
    coords_2d_mask : optional (N,) bool
        True for atoms with valid 2D observations. If None, inferred from NaN
        rows or defaults to all atoms observed.

    Returns
    -------
    SolveResult with coords_3d (N, 3) in Angstrom-like units (same scale as 2D input).
    """
    if config is None:
        config = SolveConfig()

    topology = build_topology(smiles, mol=mol)
    coords_2d = np.asarray(coords_2d, dtype=np.float64)
    mask = _resolve_reproj_mask(coords_2d, coords_2d_mask)

    if mask.all():
        validate_coords_2d(topology.mol, coords_2d)
    else:
        validate_coords_2d_partial(topology.mol, coords_2d, mask)

    frame = config.plane_frame or Plane2DFrame.default_xy_plane()

    # Retain original slot numbers without running the optimizer on missing inputs.
    slots = None
    if coords_3d_init is not None:
        starts = np.asarray(coords_3d_init, dtype=np.float64)
        if starts.ndim == 2:
            starts = starts[None]
        if starts.ndim != 3 or starts.shape[1:] != (len(coords_2d), 3):
            raise ValueError("Initial conformers must have shape (K, N, 3) or (N, 3)")
        slots = np.flatnonzero(np.isfinite(starts).all((1, 2)))
        if not len(slots):
            raise ValueError("No finite initial conformer")
        if config.include_mirror_starts:
            raise ValueError("Supplied conformers define a fixed candidate budget")
        coords_3d_init = list(starts[slots])

    if coords_3d_init is not None and not config.align_starts:
        inits = coords_3d_init
    else:
        inits = generate_initial_coords(
            topology.mol,
            coords_2d,
            config,
            frame,
            coords_3d_init=coords_3d_init,
            coords_2d_mask=mask,
        )

    result = optimize_multi_start(inits, coords_2d, topology, frame, config, reproj_mask=mask)

    if slots is not None and len(slots) < len(starts):

        def expand(a, fill=np.nan):
            values = np.asarray(a)
            full = np.full((len(starts), *values.shape[1:]), fill)
            full[slots] = values
            return full

        result.best_start_idx = int(slots[result.best_start_idx])
        result.candidate_coords_3d = expand(result.candidate_coords_3d)
        result.candidate_final_losses = expand(result.candidate_final_losses)
        log = result.diagnostics
        log["returned_steps_zero_based"] = expand(log["returned_steps_zero_based"], -1).tolist()
        log["returned_terms"] = {k: expand(v).tolist() for k, v in log["returned_terms"].items()}
        log["tracking_objective_trajectory"] = expand(log["tracking_objective_trajectory"]).tolist()
        log["full_objective_trajectory"] = expand(np.asarray(log["full_objective_trajectory"]).T).T.tolist()
    return result
