"""Exercise the public predict command with the bundled weights on CPU."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("pipeline", ["G", "GS", "GR", "GSR"])
@pytest.mark.parametrize("model", ["mollift-drugs", "mollift-peptide"])
def test_cpu_predict_with_released_model(tmp_path, model, pipeline):
    if model == "mollift-drugs":
        source = ["--input", "examples/small_molecule.json"]
    else:
        source = ["--annotation", "examples/peptide_annotation.json", "--pixels-per-angstrom", "40"]

    output = tmp_path / "prediction"
    subprocess.run(
        [sys.executable, "-m", "mollift", "predict", "--model", model, *source,
         "--device", "cpu", "--pipeline", pipeline, "--samples", "2", "--threads", "1",
         "--output", str(output)],
        cwd=ROOT,
        check=True,
        timeout=180,
    )

    report = json.loads((output / "run.json").read_text())
    assert report["status"] == "success"
    assert report["model"] == model
    assert report["pipeline"] == pipeline
    assert report["device"] == "cpu"
    index = report["selected_candidate_index"]
    assert 0 <= index < report["samples"] == 2

    if "S" in pipeline:
        assert report["solver"] == "MolLift"
        assert np.isfinite(report["solver_objectives"][index])
    if "R" in pipeline:
        assert report["versions"]["openbabel"]
        selected = report["refiner"][index]
        assert selected["accepted"] and selected["force_field"]

    structures = list(Chem.SDMolSupplier(str(output / "selected.sdf"), removeHs=False))
    assert len(structures) == 1 and structures[0] is not None
    structure = structures[0]
    assert structure.GetIntProp("candidate_index") == index
    with np.load(output / "candidates.npz") as candidates:
        mask = candidates["observed_mask"]
        assert 0 < mask.sum() < len(mask)
        atom_numbers = [atom.GetAtomicNum() for atom in structure.GetAtoms()]
        np.testing.assert_array_equal(atom_numbers, candidates["atomic_numbers"])
        coords = candidates[pipeline][index]
        assert np.isfinite(coords).all()
        # The SDF writer rounds Cartesian coordinates to four decimal places.
        np.testing.assert_allclose(structure.GetConformer().GetPositions(), coords, rtol=0, atol=1e-4)
