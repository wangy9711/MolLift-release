"""Verified GEOM identities, graph alignment, reference conformers and input views."""

from __future__ import annotations

import csv
import hashlib
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
from rdkit import Chem
from tqdm.auto import tqdm

from mollift.io import sha256_file, write_json
from mollift_generator.data.projection import synthetic_projection

# The official benchmarks are RDKit pickle files. Check the file before unpickling.
OFFICIAL = {
    "qm9": "8145250ddf23199608cdbadfe8acb823b349776baa5b81e0eb4cbdab0ce8c4e1",
    "drugs": "e15f796885829671a1644a94f2355ca29c70488308ea3622fc52a2a5eb7ff0d6",
}


def with_coords(mol: Chem.Mol, xyz: np.ndarray) -> Chem.Mol:
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.shape != (mol.GetNumAtoms(), 3) or not np.isfinite(xyz).all():
        raise ValueError("Coordinates and molecular graph do not agree")
    result = Chem.Mol(mol)
    result.RemoveAllConformers()
    conformer = Chem.Conformer(result.GetNumAtoms())
    conformer.Set3D(True)
    conformer.SetPositions(np.ascontiguousarray(xyz))
    result.AddConformer(conformer)
    return result


def heavy(mol: Chem.Mol) -> Chem.Mol:
    """Remove all atomic-number-one atoms, including those retained by RemoveHs."""
    editable = Chem.RWMol(mol)
    for i in reversed(range(editable.GetNumAtoms())):
        if editable.GetAtomWithIdx(i).GetAtomicNum() == 1:
            editable.RemoveAtom(i)
    return editable.GetMol()


def element_mappings(source, template):
    """Enumerate bijections preserving elements and adjacency, independent of bond encoding."""
    import networkx as nx

    def graph(mol):
        g = nx.Graph()
        g.add_nodes_from((a.GetIdx(), {"z": a.GetAtomicNum()}) for a in mol.GetAtoms())
        g.add_edges_from((b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds())
        return g

    match = nx.algorithms.isomorphism.GraphMatcher(
        graph(source), graph(template), node_match=lambda a, b: a["z"] == b["z"]
    )
    for count, mapping in enumerate(match.isomorphisms_iter()):
        if count >= 100_000:
            raise ValueError("Too many equivalent atom mappings")
        yield tuple(mapping[i] for i in range(source.GetNumAtoms()))


def template_order(reference, template):
    """Map reference-heavy atoms to parsed SMILES atom indices."""
    params = Chem.AdjustQueryParameters()
    params.makeBondsGeneric = True
    query = Chem.AdjustQueryProperties(Chem.Mol(reference), params)
    order = template.GetSubstructMatch(query, useChirality=False)
    n = template.GetNumAtoms()
    if len(order) != n or reference.GetNumAtoms() != n or len(set(order)) != n:
        order = next(element_mappings(reference, template), None)
    if not order:
        raise ValueError("Heavy-atom graphs are not isomorphic")
    return np.asarray(order, dtype=int)


def project_reference(reference, smiles: str, seed: int):
    """Complete hydrogens on the input graph before centering and rotating the target."""
    template = Chem.MolFromSmiles(smiles)
    if not template:
        raise ValueError("Could not parse reference SMILES")
    src = heavy(reference)
    xyz = np.empty((template.GetNumAtoms(), 3))
    xyz[template_order(src, template)] = src.GetConformer().GetPositions()
    full = Chem.AddHs(with_coords(template, xyz), addCoords=True)
    coords = np.asarray(full.GetConformer().GetPositions(), dtype=np.float32)
    if not np.isfinite(coords).all():
        raise ValueError("Nonfinite hydrogen-completed coordinates")
    return synthetic_projection(coords, np.random.default_rng(seed))[0]


def reference_digest(molecules) -> str:
    digest = hashlib.sha256()
    for i, mol in enumerate(molecules):
        atoms = tuple(a.GetAtomicNum() for a in mol.GetAtoms())
        bonds = tuple(
            sorted(
                (*sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx())), str(b.GetBondType())) for b in mol.GetBonds()
            )
        )
        xyz = np.asarray(mol.GetConformer().GetPositions(), dtype="<f8", order="C")
        if mol.GetNumConformers() != 1 or not np.isfinite(xyz).all():
            raise ValueError("Expected exactly one finite conformer per reference record")
        digest.update(i.to_bytes(8, "little"))
        digest.update(repr((atoms, bonds)).encode("utf-8"))
        digest.update(xyz.tobytes(order="C"))
    return digest.hexdigest()


class References:
    """Verify the frozen order and retain the 998 supported molecule entries."""

    def __init__(self, inputs: Path, reference: Path):
        self.inputs = Path(inputs)
        manifest = json.loads((self.inputs / "reference_manifest_998.json").read_text())
        benchmark = json.loads((self.inputs / "g1_manifest.json").read_text())
        self.dataset = benchmark["dataset"]
        expected = OFFICIAL.get(self.dataset)
        if not expected or expected != manifest["source_pickle_sha256"] or sha256_file(reference) != expected:
            raise ValueError("Wrong official test_mols.pkl or dataset. See upstream_sha256.csv.")
        with Path(reference).open("rb") as handle:
            objects = pickle.load(handle)
        self.entries = benchmark["records"]
        if len(objects) != 1000 or len(self.entries) != 998:
            raise ValueError("Unexpected number of molecules in reference set")
        self.molecules = {}
        for entry, record in zip(self.entries, manifest["references"], strict=True):
            mid, key = entry["molecule_id"], entry["smiles"]
            if (
                entry["index"] != len(self.molecules)
                or record["molecule_id"] != mid
                or record["reference_smiles"] != key
                or mid in self.molecules
                or key not in objects
            ):
                raise ValueError(f"Inconsistent reference at molecule {mid}")
            objects_for_key = objects[key]
            if len(objects_for_key) != entry["n_reference_conformers"]:
                raise ValueError(f"Unexpected reference count for {mid}")
            self.molecules[mid] = objects_for_key
        self.queries = {q["query_id"]: q for q in json.loads((self.inputs / "noise_queries.json").read_text())}

    def verify_contents(self):
        for row in tqdm(self.entries, unit="molecule"):
            if reference_digest(self.molecules[row["molecule_id"]]) != row["reference_content_sha256"]:
                raise ValueError(f"Reference content or order differs at index {row['index']}")
        print(f"{len(self.entries)} molecules and {sum(map(len, self.molecules.values()))} references verified")

    def view(self, query_id: str, source: Path | None = None):
        if query_id not in self.queries:
            raise ValueError(f"Unknown GEOM workflow query {query_id}")
        q = self.queries[query_id]
        if q["dataset"] != self.dataset:
            raise ValueError("Query names a different GEOM dataset")
        i = q["target_index"]
        key = q["molecule_id"]
        if "raw_pickle" in q:
            if source is None:
                raise ValueError("Additional test-pool targets require --source pointing to rdkit_folder")
            path = source / self.dataset / Path(q["raw_pickle"]).name
            if sha256_file(path) != q["source_sha256"]:
                raise ValueError(f"Upstream GEOM file mismatch for {query_id}")
            with path.open("rb") as handle:
                reference = pickle.load(handle)["conformers"][i]["rd_mol"]
        else:
            reference = self.molecules[key][i]
        seed = (
            int.from_bytes(hashlib.sha256(f"42|{self.dataset}|{key}|ref={i}".encode()).digest()[:4], "big")
            & 0x7FFFFFFF
        )
        if seed != q["projection_seed"]:
            raise ValueError("Projection seed mismatch")
        return project_reference(reference, q["smiles"], seed)

    def export_view(self, query: str, ratio: float, output: Path, source=None):
        xyz = self.view(query, source)
        mask = np.ones(len(xyz), dtype=bool)
        smiles = self.queries[query]["smiles"]
        numbers = [a.GetAtomicNum() for a in Chem.AddHs(Chem.MolFromSmiles(smiles)).GetAtoms()]
        if ratio != 1.0:
            with (self.inputs / "workflow_views.csv").open(newline="") as stream:
                match = next(
                    (
                        row
                        for row in csv.DictReader(stream)
                        if row["query_id"] == query and float(row["ratio"]) == ratio
                    ),
                    None,
                )
            if match is None or json.loads(match["atomic_numbers"]) != numbers:
                raise ValueError("No matching partial view with this atom order")
            mask[:] = False
            mask[json.loads(match["observed_indices"])] = True
        xy = np.where(mask[:, None], xyz[:, :2], 0)
        write_json(
            output,
            dict(
                smiles=smiles,
                units="angstrom",
                centering="provided",
                atom_representation="explicit_h",
                atomic_numbers=numbers,
                observed_mask=mask,
                coords_2d=xy,
            ),
        )


def geom_cache(inputs: Path, source: Path, output: Path, splits, *, trusted_source=False):
    """Rebuild only the requested official partitions. Never assign a fresh split."""
    from mollift_generator.data.geom_cache import connect_manifest, upsert_records
    from mollift_generator.data.geom_pickle import convert_geom_pickle

    if not trusted_source:
        raise ValueError("GEOM uses Python pickle. Use --trusted-source only for verified upstream data.")
    ds = json.loads((inputs / "g1_manifest.json").read_text())["dataset"]
    summary = f"summary_{ds}.json"
    with (inputs.parent / "upstream_sha256.csv").open(newline="") as stream:
        checks = {r["file"]: r["sha256"] for r in csv.DictReader(stream)}
    if ds not in OFFICIAL or sha256_file(source / summary) != checks[summary]:
        raise ValueError(f"Upstream {summary} differs from release")
    connection = connect_manifest(output)
    try:
        connection.execute("CREATE TABLE IF NOT EXISTS split_metadata (key TEXT PRIMARY KEY, value TEXT)")
        existing = dict(connection.execute("SELECT key, value FROM split_metadata"))
        if existing.get("dataset", ds) != ds:
            raise ValueError("Use a separate cache directory for each dataset")
        connection.execute("INSERT OR REPLACE INTO split_metadata VALUES ('dataset', ?)", (ds,))
        connection.execute("DELETE FROM split_metadata WHERE key='split_protocol'")
        connection.commit()
        batch, counts = [], Counter()
        with (inputs / "molecules.csv").open(newline="") as stream:
            for row in tqdm(csv.DictReader(stream), unit="molecule"):
                if row["split"] not in splits:
                    continue
                path = source / row["source_path"]
                if not path.resolve().is_relative_to(source.resolve()) or path.suffix != ".pickle":
                    raise ValueError("Unexpected GEOM source path")
                r = convert_geom_pickle(path, output, row["split"], max_atoms=29 if ds == "qm9" else 181)
                expected = (row["molecule_id"], row["smiles"], int(row["n_atoms"]), int(row["n_conformers"]))
                if (r.molecule_id, r.smiles, r.n_atoms, r.n_conformers) != expected:
                    raise ValueError(f"Different GEOM molecule or conformer count at {row['source_path']}")
                batch.append(r)
                counts[r.split] += 1
                if len(batch) >= 256:
                    upsert_records(connection, batch)
                    batch.clear()
        upsert_records(connection, batch)
        for split in splits:
            count = connection.execute("SELECT count(*) FROM molecules WHERE split=?", (split,)).fetchone()[0]
            if not count or count != counts[split]:
                raise ValueError(f"Unexpected number of molecules in cache for {split}")
        connection.execute(
            "INSERT OR REPLACE INTO split_metadata VALUES ('split_protocol','geomol_split0_random_1000')"
        )
        connection.commit()
        print(dict(counts))
    finally:
        connection.close()
