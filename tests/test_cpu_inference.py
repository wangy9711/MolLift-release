"""Exercise the public predict command with the bundled weights on CPU."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from mollift.cli import registry

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("model", tuple(registry()))
@pytest.mark.parametrize("pipeline", ("G", "GS", "GR", "GSR"))
def test_cpu_predict_with_released_model(tmp_path, model, pipeline):
    if not model.startswith("mollift-peptide"):
        source = ["--input", "examples/small_molecule.json"]
    else:
        source = ["--annotation", "examples/peptide_annotation.json", "--pixels-per-angstrom", "40"]

    # GR screens every refined draw. Use the standard budget for this arm.
    count = 10 if pipeline == "GR" else 2
    output = tmp_path / "prediction"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "mollift",
            "predict",
            "--model",
            model,
            *source,
            "--device",
            "cpu",
            "--pipeline",
            pipeline,
            "--samples",
            str(count),
            "--threads",
            "1",
            "--output",
            str(output),
        ],
        cwd=ROOT,
        check=True,
        timeout=600,
    )

    report = json.loads((output / "run.json").read_text())
    assert report["status"] == "success"
    assert report["model"] == model
    assert report["pipeline"] == pipeline
    assert report["device"] == "cpu"
    index = report["selected_candidate_index"]
    assert 0 <= index < report["samples"] == count

    assert report["selected_stereo"] == report["stereo_by_stage"][pipeline][index]
    assert report["stereo_by_stage"]["G"] == report["chirality"]
    if pipeline == "GSR":
        assert report["solver_selected_index"] == index and report["refiner_calls"] == 1
        assert [i for i, row in enumerate(report["stereo_by_stage"]["GSR"]) if row] == [index]
        assert report["selected_stereo"]["all_specified_pass"]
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
        assert "V3000" in (output / "selected.sdf").read_text()
        np.testing.assert_allclose(structure.GetConformer().GetPositions(), coords, rtol=0, atol=5.01e-9)
