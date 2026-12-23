"""The diagnostic must agree with the gate without modifying the Generator samples."""

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from mollift_generator.utils.chirality import chirality_correct, correct_chirality
from mollift_solver.stereo import (
    TetrahedralCheck,
    stereo_report,
    tetrahedral_restraints,
)


@pytest.mark.parametrize("explicit", [False, True])
def test_checked_stereocenters_and_original_transform(explicit):
    mol = Chem.AddHs(Chem.MolFromSmiles("C[C@H](O)CC[C@H](O)F"))
    assert AllChem.EmbedMolecule(mol, randomSeed=53) == 0
    if not explicit:
        mol = Chem.RemoveHs(mol)
    x = mol.GetConformer().GetPositions()
    baseline = x.copy()
    for sign in (1.0, -1.0):
        raw = x * [1.0, 1.0, sign]
        actual, info = chirality_correct(raw, mol)
        np.testing.assert_array_equal(actual, correct_chirality(raw, mol))
        assert info["n_centers"] == 2 and info["n_unresolved"] == 0
        assert info["depth_transform"]["n_four_neighbor_centers"] == (2 if explicit else 0)
        assert info["n_mismatch"] == (2 if sign == -1 and not explicit else 0)
        assert info["all_specified_pass"] == bool(TetrahedralCheck(mol).passing(actual).all())
    np.testing.assert_array_equal(x, baseline)
    flat = x.copy()
    flat[:, 2] = 0
    report = chirality_correct(flat, mol)[1]
    assert report["n_unresolved"] == 2 and not report["all_specified_pass"]


def test_mixed_local_implicit_h():
    mol = Chem.AddHs(Chem.MolFromSmiles("C[C@H](O)CC[C@H](O)F"))
    assert AllChem.EmbedMolecule(mol, randomSeed=53) == 0
    mol = Chem.RemoveHs(mol)
    x = mol.GetConformer().GetPositions()
    a, center, b, c = tetrahedral_restraints(mol)[0][0]
    normal = np.cross(x[b] - x[center], x[c] - x[center])
    normal /= np.linalg.norm(normal)
    x[a] -= 2 * normal.dot(x[a] - x[center]) * normal
    out, rep = chirality_correct(x, mol)
    np.testing.assert_array_equal(out, x)
    assert rep["center_states"] == [-1, 1] and rep["n_mismatch"] == 1
    assert rep["decision"] == "stereo_failed" and not rep["all_specified_pass"]


def test_ez_only_and_unspecified():
    mol = Chem.MolFromSmiles("F/C=C/F")
    x = np.array([[-1.0, 1, 0], [0.0, 0, 0], [1.0, 0, 0], [2.0, -1, 0]])
    assert chirality_correct(x, mol)[1]["decision"] == "preserved"
    x[-1, 1] = 1
    rep = chirality_correct(x, mol)[1]
    assert rep["n_centers"] == 0 and rep["n_double_bonds_failed"] == 1
    assert not rep["all_specified_pass"]
    assert stereo_report(Chem.MolFromSmiles("FC=CF"), x)["decision"] == "no_specified_stereo"
    x[-1, 1] = np.nan
    with pytest.raises(ValueError):
        stereo_report(mol, x)


def test_independent_ez_audit_resolves_near_perpendicular_as_uncertain():
    mol = Chem.MolFromSmiles("F/C=C/F")
    x = np.array([[-1.0, 1, 0], [0.0, 0, 0], [1.0, 0, 0], [2.0, -1e-11, 1]])
    assert stereo_report(mol, x)["all_specified_pass"]
    audit = stereo_report(mol, x, min_abs_cosine=1e-9)
    assert audit["decision"] == "unresolved"
    assert audit["n_double_bonds_failed"] == audit["n_double_bonds_unresolved"] == 1
    assert not audit["all_specified_pass"]


def test_python_pipeline_rejects_the_lower_loss_mirror_and_has_no_fallback(monkeypatch):
    from types import SimpleNamespace

    from mollift_solver import (
        GeneratorOutput,
        MoleculeInput,
        RefinerOutput,
        run_pipeline,
    )

    smiles = "C[C@H](O)F"
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=53) == 0
    mol = Chem.RemoveHs(mol)
    x = mol.GetConformer().GetPositions()
    mirror = x * [1.0, 1.0, -1.0]
    candidates = np.stack([mirror, x, x])
    molecule = MoleculeInput(smiles, x[:, :2], [a.GetAtomicNum() for a in mol.GetAtoms()])
    generated = GeneratorOutput(molecule=molecule, coords_3d=candidates)
    result = SimpleNamespace(
        candidate_coords_3d=candidates,
        candidate_final_losses=np.array([1.0, 2.0, 2.0]),
        frame=None,
        diagnostics={"returned_terms": {"bond": [3.0, 4.0, 5.0]}},
    )
    monkeypatch.setattr("mollift_solver.pipeline.solve_3d", lambda *args, **kwargs: result)
    selected = run_pipeline(generated)
    assert selected.diagnostics["best_start_idx"] == 1
    assert selected.diagnostics["loss_bond"] == 4.0
    calls = []

    class Refiner:
        def refine(self, chosen):
            calls.append(chosen.diagnostics["best_start_idx"])
            return RefinerOutput(molecule, mirror)

    with pytest.raises(RuntimeError, match="stereochemical check"):
        run_pipeline(generated, refiner=Refiner())
    result.candidate_coords_3d = np.stack([mirror] * 3)
    with pytest.raises(RuntimeError, match="No eligible"):
        run_pipeline(generated, refiner=Refiner())
    assert calls == [1]
