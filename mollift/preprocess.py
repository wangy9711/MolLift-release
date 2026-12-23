"""Prepare inference inputs and training caches from the published data indices."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from rdkit import Chem

from mollift.io import load_annotation, write_json


def _new_output(args):
    path = args.output
    if path.exists():
        raise FileExistsError(f"Choose a new output file: {path}")
    path.parent.mkdir(exist_ok=True, parents=True)
    return path


def _annotation(args):
    mol = load_annotation(args.annotation, args.pixels_per_angstrom)
    write_json(
        _new_output(args),
        dict(
            smiles=mol.smiles,
            atomic_numbers=mol.atomic_numbers,
            units="angstrom",
            atom_representation="heavy",
            centering="provided",
            coords_2d=mol.coords_2d,
            observed_mask=mol.coords_2d_mask,
        ),
    )


def _qm9_single(args):
    from mollift_generator.data.projection import synthetic_projection

    # GDB-9 IDs in the split CSV correspond to one XYZ file each. The graph SMILES
    # in the penultimate line uses the atom order of the original geometry.
    with (args.inputs / (args.split + ".csv")).open(newline="") as stream:
        rows = csv.DictReader(stream)
        row = next((r for r in rows if int(r["index"]) == args.id), None)
    if not row:
        raise ValueError("GDB-9 ID not in this QM9-Single partition")
    lines = (args.source / f"dsgdb9nsd_{args.id:06d}.xyz").read_text().strip().splitlines()
    n = int(lines[0])
    if n != int(row["num_atoms"]) or int(lines[1].split()[1]) != args.id:
        raise ValueError("Unexpected GDB-9 identity or atom count")
    smiles = lines[-2].split()[0]
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or "." in smiles:
        raise ValueError("Unsupported GDB-9 molecular graph")
    mol = Chem.AddHs(mol)
    raw = [line.split() for line in lines[2 : n + 2]]
    if [a.GetSymbol() for a in mol.GetAtoms()] != [r[0] for r in raw]:
        raise ValueError("Parsed SMILES atom order differs from the XYZ record")
    xyz = np.array([[float(x.replace("*^", "e")) for x in r[1:4]] for r in raw], dtype=np.float32)
    _, xy = synthetic_projection(xyz, np.random.default_rng(args.seed))
    write_json(
        _new_output(args),
        dict(
            smiles=smiles,
            atomic_numbers=[a.GetAtomicNum() for a in mol.GetAtoms()],
            units="angstrom",
            atom_representation="explicit_h",
            centering="provided",
            coords_2d=xy,
            observed_mask=[True] * n,
        ),
    )


def run(args):
    if args.kind == "annotation":
        _annotation(args)
    elif args.kind == "single":
        _qm9_single(args)
    elif args.kind == "fragment":
        from mollift.peptides import fragment_input

        fragment_input(
            args.root, args.id, _new_output(args), cif=args.cif, structure=args.structure, seed=args.seed
        )
    elif args.kind == "peptides":
        from mollift.peptides import peptide_cache

        for split in args.split:
            peptide_cache(args.root, split, verify_structures=args.verify_structures, rebuild=args.rebuild)
    elif args.kind == "geom":
        from mollift.geom import geom_cache

        geom_cache(args.inputs, args.source, args.output, args.split, trusted_source=args.trusted_source)
    else:
        from mollift.geom import References

        refs = References(args.inputs, args.reference)
        if args.kind == "references":
            refs.verify_contents()
        else:
            refs.export_view(args.query, args.ratio, _new_output(args), args.source)


def add_parser(sub):
    parser = sub.add_parser("preprocess", help="Prepare ordered coordinates and training data")
    kinds = parser.add_subparsers(dest="kind", required=True)
    ann = kinds.add_parser("annotation", help="Calibrate a pixel annotation")
    ann.add_argument("--annotation", type=Path, required=True)
    ann.add_argument("--pixels-per-angstrom", type=float)
    single = kinds.add_parser("single", help="Project a GDB-9 geometry from the QM9-Single index")
    single.add_argument("--split", choices=("train", "valid", "test"), default="test")
    single.add_argument("--id", type=int, required=True, help="Original GDB-9 ID")
    single.add_argument("--seed", type=int, default=42)
    frag = kinds.add_parser("fragment", help="Project and optionally verify one indexed, capped fragment")
    frag.add_argument("--id", required=True, help="Fragment ID")
    frag.add_argument("--cif", type=Path, help="Complete original PDB entry (.cif or .cif.gz)")
    frag.add_argument("--structure", type=Path, help="Experimental-only mmCIF from the structure bundle")
    frag.add_argument("--seed", type=int, default=42)
    pep = kinds.add_parser("peptides", help="Build graph caches from PDB-Pep shards")
    pep.add_argument("--split", choices=("train", "valid", "test"), nargs="+", required=True)
    pep.add_argument("--rebuild", action="store_true")
    pep.add_argument("--verify-structures", action="store_true")
    for p in (frag, pep):
        p.add_argument("--root", type=Path, required=True, help="Unpacked PDB-Pep index and shards")
    geom = kinds.add_parser("geom", help="Rebuild the indexed GEOM cache")
    geom.add_argument(
        "--split", choices=("train", "valid", "test", "test_pool"), nargs="+", default=["train", "valid"]
    )
    geom.add_argument("--trusted-source", action="store_true", help="Allow unpickling verified upstream data")
    refs = kinds.add_parser("references", help="Verify official GEOM references and atom order")
    view = kinds.add_parser("view", help="Recover a specific GEOM workflow input")
    view.add_argument("--query", required=True, help="Query ID in workflow_views.csv or noise_queries.json")
    view.add_argument("--ratio", type=float, choices=(0.6, 0.8, 1.0), default=1.0)
    for p in (refs, view):
        p.add_argument("--reference", type=Path, required=True, help="Official GEOM test_mols.pkl")
    for p in (geom, refs, view, single):
        p.add_argument("--inputs", type=Path, required=True, help="Dataset subdirectory of small-molecule-inputs")
    for p in (geom, view, single):
        p.add_argument(
            "--source", type=Path, required=p != view, help="rdkit_folder or directory of GDB-9 XYZ files"
        )
    for p in (ann, frag, geom, view, single):
        p.add_argument("--output", type=Path, required=True)
