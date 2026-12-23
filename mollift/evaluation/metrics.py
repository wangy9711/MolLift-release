"""Reference-dependent measurements, kept separate from conformer selection."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolAlign

from mollift.geom import with_coords
from mollift_solver.stereo import stereo_report


def proper_rmsd(predictions, reference, mask=None, *, allow_reflection=False):
    """Fixed atom order. Center, fit and score only the atoms in mask."""
    x = np.asarray(predictions, dtype=np.float64)
    y = np.asarray(reference, dtype=np.float64)
    if y.ndim != 2 or y.shape[-1] != 3 or x.shape[-2:] != y.shape or not np.isfinite(y).all():
        raise ValueError("Expected predictions (..., N, 3) and finite reference (N, 3)")
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (len(y),) or not mask.any():
            raise ValueError("Empty or incompatible scoring mask")
        x, y = x[..., mask, :], y[mask]
    flat = x.reshape(-1, len(y), 3)
    good = np.isfinite(flat).all(axis=(1, 2))
    out = np.full(len(flat), np.nan)
    if good.any():
        pred = flat[good] - flat[good].mean(axis=1, keepdims=True)
        ref = y - y.mean(axis=0)
        u, _, vh = np.linalg.svd(pred.transpose(0, 2, 1) @ ref)
        if not allow_reflection:
            u[:, :, -1] *= np.where(np.linalg.det(u @ vh) < 0, -1, 1)[:, None]
        delta = pred @ (u @ vh) - ref
        out[good] = np.sqrt(np.mean(np.sum(delta**2, axis=2), axis=1))
    return out.reshape(x.shape[:-2])


def symmetry_rmsd(predictions, reference, graph):
    """RDKit symmetry-aware fit with proper rotations, preserving failed slots."""
    xyz = np.asarray(predictions)
    ref = with_coords(graph, reference)
    result = np.full(xyz.shape[:-2], np.nan)
    for i, x in enumerate(xyz.reshape(-1, graph.GetNumAtoms(), 3)):
        if np.isfinite(x).all():
            result.flat[i] = rdMolAlign.GetBestAlignmentTransform(
                ref, with_coords(graph, x), reflect=False, numThreads=1
            )[0]
    return result


def projection_rmse(predictions, observed_xy, mask):
    """Å per visible xy component. The conditioning frame stays fixed."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return np.full(np.shape(predictions)[:-2], np.nan)
    delta = np.asarray(predictions, dtype=float)[..., mask, :2] - np.asarray(observed_xy)[mask]
    return np.sqrt(np.mean(delta * delta, axis=(-2, -1)))


def best(scores, eligible=None):
    scores = np.asarray(scores)
    ok = np.isfinite(scores)
    if eligible is not None:
        ok &= np.asarray(eligible, dtype=bool)
    return float(scores[ok].min()) if ok.any() else None


def solver_index(objectives, eligible):
    """A candidate is chosen before refinement. Equal losses retain the first slot."""
    ok = np.asarray(eligible, dtype=bool) & np.isfinite(objectives)
    return int(np.argmin(np.where(ok, objectives, np.inf))) if ok.any() else -1


def graph_for(smiles, numbers):
    graph = Chem.MolFromSmiles(str(smiles))
    if graph is None:
        raise ValueError("Invalid archive SMILES")
    if graph.GetNumAtoms() != len(numbers):
        graph = Chem.AddHs(graph)
    if not np.array_equal([a.GetAtomicNum() for a in graph.GetAtoms()], numbers):
        raise ValueError("Archive and graph atom orders differ")
    return graph


@lru_cache(maxsize=1)
def _pb_settings():
    try:
        from posebusters import PoseBusters
    except ImportError as exc:
        raise ValueError("Install the [validity] extra to enable --pb-core") from exc
    modules = PoseBusters(config="mol").config["modules"]
    distance = next(m["parameters"] for m in modules if m["function"] == "distance_geometry")
    planes = [m["parameters"] for m in modules if m["function"] == "flatness"]
    return distance, planes


def _distance_checks(mol, xyz, config):
    """Vectorize the three PoseBusters distance tests over heavy-atom pairs."""
    from rdkit.Chem.rdDistGeom import GetMoleculeBoundsMatrix

    bounds = GetMoleculeBoundsMatrix(mol, **config["bound_matrix_params"])
    # Equivalent terminal O/N bonds share the widest bounds for their element pair.
    query = Chem.MolFromSmarts("[O,N;D1;$([O,N;D1]-[*]=[O,N;D1]),$([O,N;D1]=[*]-[O,N;D1])]~[*]")
    groups = {}
    elements = np.asarray([a.GetAtomicNum() for a in mol.GetAtoms()])
    for pair in mol.GetSubstructMatches(query):
        key = tuple(sorted(elements[list(pair)]))
        groups.setdefault(key, []).append(sorted(pair))
    for matches in groups.values():
        a, b = np.asarray(matches).T
        bounds[b, a] = bounds[b, a].min()
        bounds[a, b] = bounds[a, b].max()

    heavy = np.flatnonzero(elements > 1)
    i, j = np.triu_indices(len(heavy), 1)
    a, b = heavy[i], heavy[j]
    separations = Chem.GetDistanceMatrix(mol)[a, b]
    distances = np.linalg.norm(xyz[a] - xyz[b], axis=1)
    for name, mask, tolerance in (
        ("bond_lengths", separations == 1, config["threshold_bad_bond_length"]),
        ("bond_angles", separations == 2, config["threshold_bad_angle"]),
        ("internal_steric_clash", separations > 2, config["threshold_clash"]),
    ):
        bad = distances < bounds[b, a] * (1 - tolerance)
        if name != "internal_steric_clash":
            bad |= distances > bounds[a, b] * (1 + tolerance)
        yield name, int(mask.sum()), int(np.sum(mask & bad))


def validity(graph, xyz, threshold, rmsd):
    """Screen geometry without minimizing. Amides and stereo are reported separately."""
    basic = ("mol_pred_loaded", "sanitization", "inchi_convertible", "all_atoms_connected", "no_radicals")
    planes = ("aromatic_ring_flatness", "non-aromatic_ring_non-flatness", "double_bond_flatness")
    sites = ("bond_lengths", "bond_angles", "internal_steric_clash", *planes)
    fields = (
        "n_centers",
        "n_correct",
        "n_mismatch",
        "n_unresolved",
        "n_double_bonds",
        "n_double_bonds_failed",
        "n_double_bonds_unresolved",
        "all_specified_pass",
    )
    checks = dict.fromkeys(
        (
            *basic,
            *sites,
            *(f"{k}_n" for k in sites),
            *(f"{k}_bad" for k in sites),
            *fields,
            "amide_groups",
            "amide_nonplanar",
            "pb_core",
        )
    )
    if rmsd is None or not np.isfinite(rmsd):
        return {**checks, "joint": False}
    distance, plane_settings = _pb_settings()
    from posebusters.modules import flatness, sanity

    xyz = np.asarray(xyz, dtype=np.float64)
    mol = with_coords(graph, xyz)
    checks.update(
        mol_pred_loaded=True,
        sanitization=bool(sanity.check_chemistry_using_rdkit(mol)["results"]["passes_rdkit_sanity_checks"]),
        inchi_convertible=bool(sanity.check_chemistry_using_inchi(mol)["results"]["inchi_convertible"]),
        all_atoms_connected=bool(sanity.check_all_atoms_connected(mol)["results"]["all_atoms_connected"]),
        no_radicals=bool(sanity.check_radicals(mol)["results"]["no_radicals"]),
    )
    counts = list(_distance_checks(mol, xyz, distance))
    for name, config in zip(planes, plane_settings, strict=True):
        result = flatness.check_flatness(mol, **config)["results"]
        n = int(result["num_systems_checked"])
        counts.append((name, n, n - int(result["num_systems_passed"])))
    for name, n, failed in counts:
        checks[name] = failed == 0 if n else None
        checks[name + "_n"], checks[name + "_bad"] = n, failed
    intact = all(checks[k] for k in basic) and all(failed == 0 for _, _, failed in counts)
    report = stereo_report(graph, xyz, min_abs_cosine=1e-9)
    amides = []
    for c, o, n in graph.GetSubstructMatches(Chem.MolFromSmarts("[C;X3](=[O])-[N;X3]")):
        ids = {c, o, n}
        for center in (c, n):
            ids.update(a.GetIdx() for a in graph.GetAtomWithIdx(center).GetNeighbors() if a.GetAtomicNum() > 1)
        if len(ids) >= 4:
            points = xyz[sorted(ids)]
            points = points - points.mean(axis=0)
            normal = np.linalg.svd(points, full_matrices=False)[2][-1]
            amides.append(abs(points @ normal).max() > 0.25)
    return {
        **checks,
        **{k: report[k] for k in fields},
        "amide_groups": len(amides),
        "amide_nonplanar": int(sum(amides)),
        "pb_core": intact,
        "joint": bool(intact and rmsd <= threshold),
    }
