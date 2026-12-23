"""PDB-Pep backbone metrics on the selected conformer before and after relaxation."""

from __future__ import annotations

import csv
import hashlib
from collections import defaultdict

import numpy as np

from mollift.evaluation.io import Archive

# Top8000 Ramachandran grids, rotarama_data commit 76aae74.
GRIDS = {
    "cispro": "143a3004668baefaf6749bd9c2acbe829d3b1a93059c74ba766b04f1e00f43ab",
    "general-noGPIVpreP": "ccdbc6a201ca2510119e77b0dd169ca2cdea7f2c9ed348555a3b1129f8c2b00a",
    "gly-sym": "89c75a5ac036ff3309c51b46a2412f30137827abaff4606209ed41e04fcba637",
    "ileval-nopreP": "567e1318128a50b8f44362427bf717d564749936d22d5dbfd34e5b0c17819276",
    "prepro-noGP": "1cc10b92911d47ca775f0a8131a029b42634dbe26364cece4cfdc8c85b9c3fab",
    "transpro": "092b4c0bcd2fe846a063000c83d13cbe62ff43b2dafd67ecb8a47042cce747ec",
}
STANDARD = set("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split())


def load_grids(folder):
    grids = {}
    for kind, expected in GRIDS.items():
        path = folder / f"rama8000-{kind}.data"
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected rotarama_data version at {path}")
        table = np.loadtxt(path)
        x, y = ((table[:, :2] + 179) / 2).astype(int).T
        grid = np.zeros((180, 180))
        grid[x, y] = table[:, 2]
        grids[kind] = grid
    return grids


def probability(grid, phi, psi):
    """Bilinear interpolation with wraparound in both angular dimensions."""
    x, y = ((phi + 179) / 2) % 180, ((psi + 179) / 2) % 180
    i, j = int(x), int(y)
    a, b = x - i, y - j
    u, v = (i + 1) % 180, (j + 1) % 180
    return (1 - a) * ((1 - b) * grid[i, j] + b * grid[i, v]) + a * ((1 - b) * grid[u, j] + b * grid[u, v])


def grid_name(residue, following, omega):
    if residue not in STANDARD:
        return None
    if residue == "GLY":
        return "gly-sym"
    if residue == "PRO":
        return "cispro" if abs(omega) < 90 else "transpro"
    if following == "PRO":
        return "prepro-noGP"
    return "ileval-nopreP" if residue in {"ILE", "VAL"} else "general-noGPIVpreP"


def torsion(a, b, c, d):
    axis = c - b
    axis /= np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), 1e-15)
    dot = lambda x, y: (x * y).sum(axis=-1)
    u = (a - b) - dot(a - b, axis)[:, None] * axis
    v = (d - c) - dot(d - c, axis)[:, None] * axis
    angle = np.degrees(np.arctan2(dot(np.cross(axis, u), v), dot(u, v)))
    finite = np.minimum(np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)) > 1e-10
    return np.where(finite & (np.linalg.norm(c - b, axis=1) > 1e-10), angle, np.nan)


def measure(coords, backbone, residues, grids):
    n, ca, c = np.asarray(coords, dtype=float)[backbone].transpose(1, 0, 2)
    omega = torsion(ca[:-1], c[:-1], n[1:], ca[1:])
    phi = torsion(c[:-2], n[1:-1], ca[1:-1], c[1:-1])
    psi = torsion(n[1:-1], ca[1:-1], c[1:-1], n[2:])
    eligible = outliers = 0
    for i, (p, q) in enumerate(zip(phi, psi), start=1):
        name = grid_name(residues[i], residues[i + 1], omega[i - 1])
        if name is None or not np.isfinite([p, q]).all():
            continue
        if residues[i] == "PRO" and not np.isfinite(omega[i - 1]):
            continue
        cutoff = {"general-noGPIVpreP": 0.0005, "cispro": 0.002}.get(name, 0.001)
        eligible += 1
        outliers += int(probability(grids[name], p, q) < cutoff)
    return dict(
        omega_n=len(omega),
        omega_twisted=int(np.sum((abs(omega) >= 30) & (abs(omega) <= 150))),
        rama_n=eligible,
        rama_outlier=outliers,
    )


def atom_keys(folder):
    """Map graph indices back to experimental N, CA and C atoms. Skip caps."""
    from mollift_generator.data.pdb_fragment_dataset import load_shard

    by_shard = defaultdict(list)
    with (folder / "cohorts/strict1000.csv").open() as f:
        for row in csv.DictReader(f):
            by_shard[row["shard"]].append(row)
    for shard, rows in by_shard.items():
        records = load_shard(folder, shard)
        for row in rows:
            record = records[int(row["shard_index"])]
            if row["fragment_id"] != record["fragment_id"]:
                raise ValueError(f"Unknown fragment in {shard}")
            yield row["query"], record


def score_backbone(args, package):
    grids = load_grids(args.rotarama)
    paths = {r["query"]: r["filename"] for r in package.rows("workflow/index.csv")
             if r["dataset"] == "pdb" and r["model"] == "full" and float(r["ratio"]) == 1.0}
    with Archive(args.peptides) as pep:
        targets = {r["query"]: r["filename"] for r in pep.rows("adaptation/index.csv")}
        for query, record in atom_keys(args.fragments):
            with pep.arrays(targets[query]) as target, package.arrays(paths[query]) as pred:
                order, mask = target["order"], target["experimental_atom_mask"]
                if not np.array_equal(record["experimental_atom_mask"][order], mask):
                    raise ValueError(f"Experimental atoms disagree for {query}")
                if not np.array_equal(record["atomic_numbers"][order], pred["atomic_numbers"]):
                    raise ValueError(f"Atom order differs for {query}")
                atoms = defaultdict(dict)
                for idx in np.flatnonzero(mask):
                    a = record["atom_mapping"][order[idx]]
                    atoms[a["label_seq_id"], a["source_residue"]][a["atom_name"]] = idx
                keys = sorted(atoms)
                backbone = [[atoms[k][name] for name in ("N", "CA", "C")] for k in keys]
                residues = [k[1] for k in keys]
                i = int(pred["solver_index"])
                if i < 0 or i != int(pred["selected_index"]):
                    raise ValueError(f"Expected a matched before/after pair for {query}")
                for stage, xyz in (("GS", pred["solved"][i]), ("GSR", pred["selected"]),
                                   ("reference", target["reference"])):
                    yield dict(query=query, stage=stage, **measure(xyz, backbone, residues, grids))
