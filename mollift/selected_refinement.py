"""Select from Solver outputs without reference data. Refine that index once."""

import numpy as np

from mollift.selection import select_candidate
from mollift_refiner import OpenBabelRefiner, OpenBabelRefinerConfig
from mollift_solver import Plane2DFrame, SolverOutput
from mollift_solver.stereo import (
    TetrahedralCheck,
    double_bond_passing,
    double_bond_restraints,
)


def stereo_mask(molecule, coords):
    graph = molecule.to_rdkit_mol()
    tetra = TetrahedralCheck(graph)
    ez = double_bond_restraints(graph)
    return np.array(
        [
            bool(np.isfinite(x).all() and tetra.passing(x).all() and double_bond_passing(ez, x).all())
            for x in coords
        ],
        dtype=bool,
    )


def choose_solver(molecule, coords, objectives):
    xyz = np.asarray(coords, dtype=np.float64)
    loss = np.asarray(objectives, dtype=np.float64)
    if xyz.shape != (len(loss), len(molecule.atomic_numbers), 3) or loss.ndim != 1:
        raise ValueError("Require one Solver objective per input-ordered 3D candidate")
    flags = stereo_mask(molecule, xyz)
    i = select_candidate("GS", xyz, loss, stereo_eligible=flags)
    return i, flags


def refine_selected(molecule, coords, objectives, refiner=None):
    """Return a K-slot coordinate array with at most one finite row, plus an audit record."""
    i, flags = choose_solver(molecule, coords, objectives)
    out = np.full(np.shape(coords), np.nan, dtype=np.float64)
    info = dict(
        solver_stereo_eligible=flags.tolist(),
        solver_selected_index=i,
        selection_rule="stereo_eligible_minimum_solver_objective_then_original_index",
        refiner_calls=0,
        selected_candidate_index=None,
        refiner=[],
        selection_status="no_eligible_solver_candidate",
    )
    if i is None:
        return out, info
    item = SolverOutput(
        molecule=molecule,
        coords_3d=np.asarray(coords[i], dtype=np.float64).copy(),
        objective=float(objectives[i]),
        diagnostics={"frame": Plane2DFrame.default_xy_plane(), "refiner_solver_candidate_idx": i},
    )
    if refiner is None:
        refiner = OpenBabelRefiner(OpenBabelRefinerConfig(refine_top_m=1))
    r = refiner.refine(item)
    md = dict(r.metadata, source_candidate_idx=i)
    rmse = md.get("projection_rmse_after")
    ok = bool(
        r.accepted
        and r.energy is not None
        and np.isfinite(r.energy)
        and rmse is not None
        and np.isfinite(rmse)
        and np.isfinite(r.coords_3d).all()
        and stereo_mask(molecule, [r.coords_3d])[0]
    )
    rec = dict(
        source_candidate_idx=i,
        accepted=ok,
        status=r.status,
        failure_reason=r.failure_reason,
        energy=r.energy,
        force_field=md.get("force_field"),
        projection_rmse=rmse,
        metadata=md,
    )
    info.update(
        refiner_calls=1, refiner=[rec], selection_status="returned" if ok else "selected_refinement_failed"
    )
    if ok:
        out[i] = r.coords_3d
        info["selected_candidate_index"] = i
    return out, info
