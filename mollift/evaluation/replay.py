"""Recompute Solver and Refiner outputs from saved starts, without resampling."""

from __future__ import annotations

import numpy as np


def _delta(a, b):
    comparable = np.isfinite(a) & np.isfinite(b)
    return float(np.max(np.abs(a[comparable] - b[comparable]))) if comparable.any() else None


def replay(
    smiles,
    xy,
    mask,
    atomic_numbers,
    starts,
    *,
    solved,
    objectives,
    eligible,
    selected,
    selected_index,
    align_starts=False,
):
    """Compare stage results. Only the observed xy components are passed to the Solver."""
    import torch

    from mollift.stages import refine_once, solve_starts
    from mollift_solver import MoleculeInput, SolveConfig

    torch.set_num_threads(1)
    molecule = MoleculeInput(
        str(smiles),
        np.where(mask[:, None], xy, 0.0).astype(float),
        atomic_numbers,
        coords_2d_mask=mask,
    )
    if np.isfinite(starts).all(axis=(1, 2)).any():
        result = solve_starts(molecule, starts, SolveConfig(align_starts=align_starts))
        xyz, costs = result.candidate_coords_3d, result.candidate_final_losses
    else:
        xyz = np.full(starts.shape, np.nan)
        costs = np.full(len(starts), np.nan)
    final, log = refine_once(molecule, xyz, costs)
    i, j = log["solver_selected_index"], log["selected_candidate_index"]
    return dict(
        replayed_solver_slot=None if i is None else i + 1,
        replayed_slot=None if j is None else j + 1,
        replayed_refiner_calls=log["refiner_calls"],
        same_returned_slot=(-1 if j is None else j) == selected_index,
        eligibility_changes=int(np.count_nonzero(eligible != np.asarray(log["solver_stereo_eligible"]))),
        same_finite_S=np.array_equal(np.isfinite(xyz), np.isfinite(solved)),
        same_finite_objectives=np.array_equal(np.isfinite(costs), np.isfinite(objectives)),
        max_delta_objective=_delta(costs, objectives),
        max_delta_S=_delta(xyz, solved),
        max_delta_R=None if j is None or selected_index < 0 else _delta(final[j], selected),
    )
