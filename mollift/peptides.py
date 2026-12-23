"""Read indexed PDB-Pep shards and recover capped fragments from PDB mmCIF."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem

from mollift.io import write_json
from mollift_generator.data.projection import synthetic_projection


def capped_template(sequence: str, start: int):
    """Return the capped graph and its (label_seq_id, atom_name) keys in graph order."""
    base = Chem.MolFromSequence(sequence)
    if not base or not sequence.isalpha() or not sequence.isupper():
        raise ValueError("Expected an uppercase sequence of standard amino acids")
    graph = Chem.RWMol(base)
    keys = []
    for atom in graph.GetAtoms():
        info = atom.GetPDBResidueInfo()
        pos = start + info.GetResidueNumber() - 1
        name = info.GetName().strip()
        # In an asymmetric carbon branch the longer chain has locant 1.
        if name in {"CG1", "CG2"}:
            group = next(a for a in atom.GetNeighbors() if a.GetPDBResidueInfo().GetName().strip() == "CB")
            branches = [
                a for a in group.GetNeighbors() if a.GetPDBResidueInfo().GetName().strip() in {"CG1", "CG2"}
            ]
            if len(branches) == 2 and branches[0].GetDegree() != branches[1].GetDegree():
                name = "CG1" if atom.GetDegree() == 2 else "CG2"
        keys.append((pos, name))

    end = start + len(sequence) - 1
    terminal = keys.index((end, "OXT"))
    graph.RemoveAtom(terminal)
    keys.pop(terminal)
    cap_start = len(keys)
    for position, name in [(start - 1, "CA"), (start - 1, "C"), (start - 1, "O"), (end + 1, "N"), (end + 1, "CA")]:
        graph.AddAtom(Chem.Atom(name[0]))
        keys.append((position, name))
    a, c, o, n, b = range(cap_start, cap_start + 5)
    for i, j in [(a, c), (c, keys.index((start, "N"))), (keys.index((end, "C")), n), (n, b)]:
        graph.AddBond(i, j, Chem.BondType.SINGLE)
    graph.AddBond(c, o, Chem.BondType.DOUBLE)
    mol = graph.GetMol()
    Chem.SanitizeMol(mol)
    return mol, keys


def validate_graph(record: dict) -> np.ndarray:
    """Check elements, bonds, residue keys, masks and array shapes. Return the SMILES permutation."""
    mol, keys = capped_template(record["sequence"], int(record["start_label_seq_id"]))
    mapping = record["atom_mapping"]
    n = len(keys)
    if [(a["label_seq_id"], a["atom_name"]) for a in mapping] != keys:
        raise ValueError("Protein atom keys do not match the capped graph")
    for atom, source in zip(mol.GetAtoms(), mapping):
        if atom.GetPDBResidueInfo():
            residue = source["source_residue"]
            if atom.GetPDBResidueInfo().GetResidueName() != ("MET" if residue == "MSE" else residue):
                raise ValueError("Source residue and sequence disagree")
    if not np.array_equal([a.GetAtomicNum() for a in mol.GetAtoms()], record["atomic_numbers"]):
        raise ValueError("Element order differs from the capped graph")
    bonds = {
        (
            min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
            max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
            b.GetBondTypeAsDouble(),
        )
        for b in mol.GetBonds()
    }
    stored = {
        (min(a, b), max(a, b), t) for (a, b), t in zip(record["bond_index"].T, record["bond_type"], strict=True)
    }
    if bonds != stored or len(stored) != len(record["bond_type"]):
        raise ValueError("Capped graph connectivity does not match")
    mask = np.arange(n) < n - 5
    if not np.array_equal(mask, record["experimental_atom_mask"]) or not np.array_equal(
        ~mask, record["cap_atom_mask"]
    ):
        raise ValueError("Expected the two caps to account for exactly five masked atoms")
    xyz = np.asarray(record["coordinates"])
    if xyz.shape != (n, 3) or not np.isfinite(xyz).all() or record["atom_features"].shape != (n, 72):
        raise ValueError("Invalid coordinates or graph features")
    if Chem.MolToSmiles(mol, isomericSmiles=True) != record["smiles"]:
        raise ValueError("Capped graph SMILES mismatch. Check RDKit version.")
    order = np.array(list(mol.GetPropsAsDict(includePrivate=True, includeComputed=True)["_smilesAtomOutputOrder"]))
    if not np.array_equal(np.sort(order), np.arange(n)):
        raise ValueError("Invalid SMILES permutation")
    return order


def _source_atom(item):
    if item["source_residue"] == "MSE" and item["atom_name"] == "SD":
        return "SE"
    return item["atom_name"]


def check_mmcif(record: dict, path: Path, *, complete_chain=False) -> np.ndarray:
    """Read model 1, select one coherent alternate per residue and check against atom keys."""
    import gemmi

    block = gemmi.cif.read(str(path)).sole_block()
    entry = block.find_value("_entry.id")
    if entry and entry.upper() != record["pdb_id"].upper():
        raise ValueError(f"Unexpected PDB entry in {path}")
    names = (
        "label_asym_id label_seq_id label_comp_id label_atom_id label_alt_id occupancy "
        "Cartn_x Cartn_y Cartn_z type_symbol pdbx_PDB_model_num auth_seq_id pdbx_PDB_ins_code id"
    )
    atoms = block.find("_atom_site.", names.split())
    wanted = defaultdict(dict)
    for i, item in enumerate(record["atom_mapping"]):
        if complete_chain or record["experimental_atom_mask"][i]:
            wanted[item["label_seq_id"]][_source_atom(item)] = i
    groups = defaultdict(lambda: defaultdict(list))
    for row in atoms:
        if row.str(0) != record["label_asym_id"] or row.str(10) not in ("", "1"):
            continue
        if not row.str(1).isdigit():
            continue
        pos, name = int(row.str(1)), row.str(3).upper()
        if pos not in wanted or name not in wanted[pos]:
            continue
        idx = wanted[pos][name]
        item = record["atom_mapping"][idx]
        if (row.str(2).upper(), row.str(11), row.str(12)) != (
            item["source_residue"],
            item["auth_seq_id"],
            item["insertion_code"],
        ):
            continue
        symbol = Chem.GetPeriodicTable().GetElementSymbol(int(record["atomic_numbers"][idx])).upper()
        if name == "SE" and item["source_residue"] == "MSE":
            symbol = "SE"
        if row.str(9).upper() != symbol or (not complete_chain and int(row.str(13)) != idx + 1):
            raise ValueError(f"Element or index mismatch in {path.name} at atom {idx}")
        xyz = tuple(float(row.str(j)) for j in (6, 7, 8))
        groups[pos][name].append((row.str(4), float(row.str(5)), xyz))

    xyz = np.zeros_like(record["coordinates"], dtype=np.float32)
    for pos, targets in wanted.items():
        options = groups[pos]
        alternates = {x[0] for records in options.values() for x in records} | {""}
        complete = []
        for alt in sorted(alternates):
            selected = {}
            for name in targets:
                group = [x for x in options[name] if x[0] in ("", alt)]
                if group:
                    selected[name] = max(group, key=lambda x: (x[1], x[0] == "", x[0] == "A", x[0]))
            if len(selected) == len(targets):
                low = min(x[1] for x in selected.values())
                if low >= 0.5:
                    complete.append(((low, alt == "", alt == "A", alt), selected))
        if not complete:
            raise ValueError(f"Incomplete or low-occupancy residue at {path.name} position {pos}")
        for name, (_, _, coords) in max(complete, key=lambda item: item[0])[1].items():
            xyz[targets[name]] = coords
    mask = np.ones(len(xyz), dtype=bool) if complete_chain else record["experimental_atom_mask"]
    if not np.array_equal(xyz[mask], np.asarray(record["coordinates"], dtype=np.float32)[mask]):
        raise ValueError(f"Coordinates differ from source {path.name}")
    if not complete_chain and len(atoms) != int(mask.sum()):
        raise ValueError("Extraneous atom rows in experimental structure")
    return xyz[mask]


def manifest(root: Path, split: str | None = None):
    import pandas as pd

    data = pd.read_parquet(root / "manifests/fragments.parquet")
    if data.fragment_id.duplicated().any() or data.duplicated(["shard", "shard_index"]).any():
        raise ValueError("Nonunique fragment identities or shard positions")
    if split is not None:
        data = data[data.split == split]
    if data.empty:
        raise ValueError("No fragments found for this split")
    return data


def load_record(root: Path, row) -> dict:
    from mollift_generator.data.pdb_fragment_dataset import load_shard

    records = load_shard(root, row.shard)
    record = records[int(row.shard_index)]
    if record["fragment_id"] != row.fragment_id or record["split"] != row.split:
        raise ValueError("Different fragment in manifest and shard")
    return record


def fragment_input(root: Path, fragment_id: str, output: Path, *, cif=None, structure=None, seed=42):
    """Export a centered projection in parsed SMILES order, free of reference coordinates."""
    if not re.fullmatch("[0-9a-f]{64}", fragment_id):
        raise ValueError("Expected a fragment SHA-256 identifier")
    rows = manifest(root)
    matches = rows[rows.fragment_id == fragment_id]
    if matches.empty:
        raise ValueError("Fragment not found in manifest")
    record = load_record(root, matches.iloc[0])
    order = validate_graph(record)
    if cif:
        check_mmcif(record, cif, complete_chain=True)
    if structure:
        check_mmcif(record, structure)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0, int(fragment_id[:15], 16)]))
    _, xy = synthetic_projection(record["coordinates"], rng=rng)
    write_json(
        output,
        dict(
            smiles=record["smiles"],
            units="angstrom",
            atom_representation="heavy",
            centering="provided",
            atomic_numbers=record["atomic_numbers"][order],
            observed_mask=[True] * len(order),
            coords_2d=xy[order],
        ),
    )


def graph_features(record: dict):
    """Unweighted bond distances and the scaled nonzero modes of the graph Laplacian."""
    from scipy.sparse.csgraph import shortest_path

    n = len(record["atomic_numbers"])
    adj = np.zeros((n, n), dtype=np.float32)
    i, j = record["bond_index"]
    adj[i, j] = adj[j, i] = 1
    distances = shortest_path(adj, directed=False, unweighted=True)
    if not np.isfinite(distances).all():
        raise ValueError("Disconnected graph in peptide shard")
    values, vectors = np.linalg.eigh(np.diag(adj.sum(axis=1)) - adj)
    scale = np.zeros_like(values, dtype=np.float32)
    keep = (values > 0) & (values / max(float(values.sum()), 1e-12) >= 1e-4)
    scale[keep] = 1 / np.sqrt(np.maximum(values[keep], 1e-12))
    scale[0] = 0
    return dict(
        fragment_id=record["fragment_id"],
        shortest_path=distances.astype(np.uint16),
        prior_node_attr=scale,
        prior_evecs=vectors.astype(np.float32),
    )


def peptide_cache(root: Path, split: str, *, verify_structures=False, rebuild=False):
    import torch
    from tqdm.auto import tqdm

    from mollift_generator.data.pdb_fragment_dataset import load_shard

    groups = manifest(root, split).groupby("shard", sort=True)
    for relative, rows in tqdm(groups, total=len(groups), unit="shard"):
        records = load_shard(root, relative)
        target = root / "derived_cache/graph_v1" / Path(relative).relative_to("fragments")
        ids = rows.sort_values("shard_index").fragment_id.tolist()
        if ids != [r["fragment_id"] for r in records] or any(r["split"] != split for r in records):
            raise ValueError(f"Manifest mismatch in {relative}")
        if verify_structures:
            for record in records:
                check_mmcif(record, root / "structures" / split / (record["fragment_id"] + ".cif"))
        if target.exists() and not rebuild:
            saved = load_shard(root, relative, derived=True)
            if [row["fragment_id"] for row in saved] != ids:
                raise ValueError(f"Stale cache for {relative}. Rebuild with --rebuild.")
            continue
        for record in records:
            validate_graph(record)
        target.parent.mkdir(exist_ok=True, parents=True)
        temporary = target.with_suffix(".pt.tmp")
        torch.save([graph_features(r) for r in records], temporary)
        temporary.replace(target)
