"""Graph validation, projection preparation and graph-only inference."""

import json
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from mollift.cli import main
from mollift.io import load_annotation, load_input
from mollift.peptides import capped_template, graph_features, validate_graph
from mollift.predict import candidate_seed

ROOT = Path(__file__).resolve().parents[1]


def test_chemical_atom_keys_and_capped_graph():
    mol, keys = capped_template("AMIVG", 12)
    n = mol.GetNumAtoms()
    assert len(set(keys)) == len(keys) == n
    assert keys[-5:] == [(11, "CA"), (11, "C"), (11, "O"), (17, "N"), (17, "CA")]
    for i, j in [(14, "CG1"), (14, "CG2"), (15, "CG1"), (15, "CG2")]:
        a = mol.GetAtomWithIdx(keys.index((i, j)))
        assert a.GetDegree() == (2 if (i, j) == (14, "CG1") else 1)
    mapping = []
    for atom, (position, name) in zip(mol.GetAtoms(), keys):
        info = atom.GetPDBResidueInfo()
        source = info.GetResidueName() if info else "GLY"
        mapping.append(
            dict(label_seq_id=position, atom_name=name, source_residue="MSE" if source == "MET" else source)
        )
    mask = np.arange(n) < n - 5
    record = dict(
        sequence="AMIVG",
        start_label_seq_id=12,
        atom_mapping=mapping,
        fragment_id="unit",
        smiles=Chem.MolToSmiles(mol),
        atomic_numbers=[a.GetAtomicNum() for a in mol.GetAtoms()],
        atom_features=np.zeros((n, 72)),
        coordinates=np.zeros((n, 3)),
        bond_index=np.array([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]).T,
        bond_type=np.array([b.GetBondTypeAsDouble() for b in mol.GetBonds()]),
        experimental_atom_mask=mask,
        cap_atom_mask=~mask,
    )
    order = validate_graph(record)
    target = Chem.MolFromSmiles(record["smiles"])
    assert [record["atomic_numbers"][i] for i in order] == [a.GetAtomicNum() for a in target.GetAtoms()]
    dense = graph_features(record)
    np.testing.assert_array_equal(dense["shortest_path"], Chem.GetDistanceMatrix(mol))
    record["cap_atom_mask"][0] = True
    with pytest.raises(ValueError, match="caps"):
        validate_graph(record)


def test_annotation_roundtrip(tmp_path):
    source = ROOT / "examples/peptide_annotation.json"
    output = tmp_path / "calibrated.json"
    main(
        [
            "preprocess",
            "annotation",
            "--annotation",
            str(source),
            "--pixels-per-angstrom",
            "40",
            "--output",
            str(output),
        ]
    )
    expected = load_annotation(source, 40)
    observed = load_input(output)
    np.testing.assert_array_equal(observed.coords_2d, expected.coords_2d)
    np.testing.assert_array_equal(observed.coords_2d_mask, expected.coords_2d_mask)
    with pytest.raises(SystemExit):
        main(["preprocess", "annotation", "--annotation", str(source), "--output", str(output)])


def test_masking_all_observations_keeps_input_graph(tmp_path):
    source = ROOT / "examples/small_molecule.json"
    cmd = [
        "predict",
        "--input",
        str(source),
        "--device",
        "cpu",
        "--model",
        "mollift-qm9",
        "--checkpoint-dir",
        str(ROOT / "checkpoints"),
        "--samples",
        "1",
        "--no-projection",
        "--sample-id",
        "8UHN",
        "--output",
        str(tmp_path / "run"),
    ]
    with pytest.raises(SystemExit):
        main(cmd + ["--pipeline", "GS"])
    main(cmd + ["--pipeline", "G"])
    record = json.loads((tmp_path / "run/run.json").read_text())
    assert record["graph_only"] and record["candidate_seeds"] == [candidate_seed(42, "8UHN", 0)]
    assert record["candidate_projection_component_rmse"] is None
    with np.load(tmp_path / "run/candidates.npz") as d:
        assert not d["observed_mask"].any()
        assert np.isfinite(d["G"]).all()


def test_capped_peptide_retains_two_specified_centers(tmp_path):
    from rdkit.Chem import FindMolChiralCenters

    from mollift.geom import with_coords

    source = ROOT / "examples/peptide.json"
    target = tmp_path / "peptide"
    main(
        [
            "predict",
            "--input",
            str(source),
            "--device",
            "cpu",
            "--model",
            "mollift-peptide",
            "--checkpoint-dir",
            str(ROOT / "checkpoints"),
            "--seed",
            "42",
            "--samples",
            "10",
            "--output",
            str(target),
        ]
    )
    graph = load_input(source).to_rdkit_mol()
    expected = FindMolChiralCenters(graph, includeUnassigned=True, useLegacyImplementation=False)
    record = json.loads((target / "run.json").read_text())
    assert expected == [(8, "S"), (17, "S")]
    assert all(check["n_centers"] == 2 for check in record["stereo_by_stage"]["G"])
    selected = record["solver_selected_index"]
    assert record["refiner_calls"] == 1 and record["selected_candidate_index"] == selected
    losses = np.where(record["solver_stereo_eligible"], record["solver_objectives"], np.inf)
    assert selected == int(losses.argmin())
    with np.load(target / "candidates.npz") as arrays:
        for key in ("GS", "GSR"):
            inferred = with_coords(graph, arrays[key][selected])
            Chem.RemoveStereochemistry(inferred)
            Chem.AssignStereochemistryFrom3D(inferred)
            assert (
                FindMolChiralCenters(inferred, includeUnassigned=True, useLegacyImplementation=False) == expected
            )
