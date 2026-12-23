"""GEOM per-reference and ensemble measurements, with explicit failed targets."""

from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolAlign

from mollift.evaluation.metrics import proper_rmsd
from mollift.geom import References, element_mappings, heavy, with_coords


def _ensemble_distances(xyz, references, template):
    predictions = [heavy(with_coords(template, x)) for x in xyz]
    d = np.empty((len(references), len(xyz)))
    for i, molecule in enumerate(references):
        ref = heavy(molecule)
        maps = None
        for j, pred in enumerate(predictions):
            try:
                d[i, j] = rdMolAlign.GetBestRMS(ref, pred)
            except RuntimeError:
                if maps is None:
                    maps = [[(p, r) for r, p in enumerate(m)] for m in element_mappings(ref, pred)]
                    if not maps:
                        raise ValueError("No element-preserving atom correspondence")
                d[i, j] = min(rdMolAlign.GetAlignmentTransform(pred, ref, atomMap=m)[0] for m in maps)
    return d


def _read(package, folder, entry, template):
    path = f"{folder}/molecules/{entry['index']:06d}.npz"
    if not package.exists(path):
        return None, None
    with package.arrays(path) as d:
        if str(d["molecule_id"]) != entry["molecule_id"]:
            raise ValueError(f"Molecule ID mismatch in {path}")
        if "atomic_numbers" in d and not np.array_equal(
            d["atomic_numbers"], [a.GetAtomicNum() for a in template.GetAtoms()]
        ):
            raise ValueError(f"Incompatible atomic numbers in {path}")
        xyz = np.asarray(d["coords"], dtype=float)
        if xyz.ndim != 3 or xyz.shape[1:] != (template.GetNumAtoms(), 3):
            raise ValueError(f"Coordinate shape mismatch in {path}")
        indices = d["target_reference_index"] if "target_reference_index" in d else None
        if indices is not None and len(indices) != len(xyz):
            raise ValueError(f"Missing target indices in {path}")
        return xyz, indices


def _ensemble(base, xyz, references, graph, threshold):
    failed = dict(**base, cov_r=0.0, cov_p=0.0, mat_r=None, mat_p=None)
    if xyz is None or len(xyz) != 2 * len(references) or not np.isfinite(xyz).all():
        return {**failed, "status": "missing_or_incomplete"}
    try:
        d = _ensemble_distances(xyz, references, graph)
    except ValueError as exc:
        return {**failed, "status": str(exc)}
    recall, precision = d.min(axis=1), d.min(axis=0)
    return dict(
        **base,
        cov_r=np.mean(recall < threshold),
        cov_p=np.mean(precision < threshold),
        mat_r=recall.mean(),
        mat_p=precision.mean(),
        status="scored",
    )


def _targets(base, xyz, targets, references, graph, threshold, projected):
    mapping_cache = {}
    if xyz is not None and len(xyz):
        mask = np.array([atom.GetAtomicNum() > 1 for atom in graph.GetAtoms()])
        template = heavy(graph)
    for i, ref in enumerate(references):
        scores = np.empty(0)
        if xyz is not None and len(xyz):
            draws = xyz[targets == i] if projected else xyz[:1]
            if len(draws):
                # Upstream conformers under one SMILES can carry different graphs.
                source = heavy(ref)
                key = (
                    tuple(a.GetAtomicNum() for a in source.GetAtoms()),
                    tuple(
                        sorted(tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in source.GetBonds())
                    ),
                )
                if key not in mapping_cache:
                    mapping_cache[key] = list(element_mappings(source, template))
                truth = source.GetConformer().GetPositions()
                predictions = draws[:, mask, :]
                scores = np.full(len(draws), np.inf)
                for order in mapping_cache[key]:
                    scores = np.minimum(scores, proper_rmsd(predictions[:, order], truth))
        for k in (1, 2, 5, 10) if projected else (1,):
            prefix = scores[:k]
            finite = prefix[np.isfinite(prefix)]
            value = float(finite.min()) if len(finite) else None
            yield dict(
                **base,
                target=i,
                k=k,
                rmsd=value,
                recover=bool(value is not None and value <= threshold),
                recover_1A=bool(value is not None and value <= 1.0),
                status="scored" if value is not None else "unscored",
            )


def score_geom(args, package):
    refs = References(args.inputs, args.reference)
    ds, method = refs.dataset, args.method
    threshold = 0.5 if ds == "qm9" else 0.75
    projected = method.endswith("_proj")
    folder = method + ("/k10_full_998" if projected and not args.ensemble else "/full_998")
    if not package.exists(folder + "/parameters.json"):
        raise ValueError(f"Unknown method or budget: {folder}")
    if package.json(folder + "/parameters.json").get("dataset", ds) != ds:
        raise ValueError("Archive and reference dataset disagree")
    for entry in refs.entries:
        if args.index is not None and entry["index"] != args.index:
            continue
        key = entry["molecule_id"]
        base = dict(dataset=ds, method=method, index=entry["index"], molecule_id=key)
        mol = Chem.MolFromSmiles(entry["smiles"])
        graph = Chem.AddHs(mol) if mol is not None else None
        xyz, targets = _read(package, folder, entry, graph) if graph else (None, None)
        molecules = refs.molecules[key]
        if args.ensemble:
            yield _ensemble(base, xyz, molecules, graph, threshold)
        else:
            if projected and xyz is not None and targets is None:
                raise ValueError("Projected draws require target_reference_index")
            yield from _targets(base, xyz, targets, molecules, graph, threshold, projected)
