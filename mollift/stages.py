"""Common Solver and Refiner entry points for the command-line workflows."""

from __future__ import annotations

import ctypes
import sys

from mollift_solver import solve_3d


def solve_starts(molecule, batch, config):
    """Keep all supplied slots in their original order."""
    return solve_3d(
        molecule.smiles,
        molecule.coords_2d,
        coords_3d_init=batch,
        coords_2d_mask=molecule.coords_2d_mask,
        config=config,
        mol=molecule.to_rdkit_mol(),
    )


def refine_once(molecule, solved, objectives):
    """Select one candidate at S. On Linux reset the C RNG used by Open Babel."""
    from mollift.selected_refinement import refine_selected

    if sys.platform.startswith("linux"):
        ctypes.CDLL(None).srand(42)
    return refine_selected(molecule, solved, objectives)
