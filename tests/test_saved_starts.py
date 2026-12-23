"""Saved batches and generated batches share Solver selection and serialization."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from rdkit import Chem

from mollift.cli import main
from mollift.evaluation.replay import replay
from mollift.io import load_input, load_starts, write_sdf
from mollift.selected_refinement import refine_selected
from mollift_solver import MoleculeInput, SolveConfig, solve_3d
from mollift_solver.geometry import geometry_penalty
from mollift_solver.stereo import TetrahedralCheck


@pytest.fixture
def batch(tmp_path):
    path = tmp_path / "input.json"
    path.write_text(
        json.dumps(
            dict(
                smiles="CCO",
                units="angstrom",
                atom_representation="heavy",
                atomic_numbers=[6, 6, 8],
                observed_mask=[True, False, True],
                centering="provided",
                coords_2d=[[0, 0], [0, 0], [2.4, 0.9]],
            )
        )
    )
    starts = np.array(
        [[[0, 0, 0], [1.4, -0.5, -0.3], [2.4, 0.9, 0.4]], [[0, 0, 0], [1.4, -0.5, 0.3], [2.4, 0.9, -0.4]]],
        dtype=float,
    )
    return path, starts


@pytest.mark.parametrize("aligned", [False, True])
def test_cli_preserves_frame_choice_and_missing_slots(tmp_path, batch, aligned):
    path, xyz = batch
    xyz = np.concatenate([xyz, xyz[:1]])
    xyz[0] = np.nan
    archive, out = tmp_path / "starts.npz", tmp_path / "run"
    np.savez(archive, initial=xyz)
    main(
        [
            "solve",
            "--input",
            str(path),
            "--starts",
            str(archive),
            "--array",
            "initial",
            "--samples",
            "2",
            "--pipeline",
            "GS",
            "--solver-steps",
            "46",
            "--output",
            str(out),
        ]
        + (["--align-starts"] if aligned else [])
    )
    stats = json.loads((out / "run.json").read_text())
    assert stats["samples"] == 2 and stats["finite_starts"] == 1
    assert stats["selected_candidate_index"] == stats["solver_selected_index"] == 1
    assert stats["solver_stereo_eligible"] == [False, True]
    assert stats["solver_objectives"][0] is None
    assert stats["refiner_calls"] == 0 and stats["align_starts"] is aligned
    molecule = load_input(path)
    result = solve_3d(
        molecule.smiles,
        molecule.coords_2d,
        xyz[1],
        coords_2d_mask=molecule.coords_2d_mask,
        config=SolveConfig(steps=46, align_starts=aligned),
    )
    with np.load(out / "candidates.npz") as arr:
        np.testing.assert_array_equal(arr["initial"], xyz[:2])
        assert np.isnan(arr["GS"][0]).all()
        np.testing.assert_array_equal(arr["GS"][1], result.candidate_coords_3d[0])
    diagnostics = json.loads((out / "solver_diagnostics.json").read_text())
    assert diagnostics["returned_steps_zero_based"][0] == -1
    assert diagnostics["returned_terms"]["geometry"][0] is None


def test_no_starts_cannot_create_new_candidates(tmp_path, batch):
    path, xyz = batch
    xyz[:] = np.nan
    archive, out = tmp_path / "empty.npz", tmp_path / "run"
    np.savez(archive, G=xyz)
    with pytest.raises(SystemExit):
        main(["solve", "--input", str(path), "--starts", str(archive), "--output", str(out)])
    report = json.loads((out / "run.json").read_text())
    assert report["status"] == "failed" and report["refiner_calls"] == 0
    assert report["selected_candidate_index"] is None
    assert not (out / "selected.sdf").exists()
    with pytest.raises(ValueError, match="No finite initial"):
        solve_3d("CCO", load_input(path).coords_2d, xyz)
    np.savez(archive, G=xyz, atomic_numbers=[6, 8, 6])
    with pytest.raises(ValueError, match="atomic_numbers"):
        load_starts(archive, "G", load_input(path))
    with pytest.raises(ValueError, match="Select"):
        load_starts(archive, "G", load_input(path), 3)


def test_refinement_failure_does_not_trigger_reselection(batch):
    path, xyz = batch

    class Reject:
        calls = []

        def refine(self, item):
            self.calls.append(item.diagnostics["refiner_solver_candidate_idx"])
            return SimpleNamespace(
                accepted=False, metadata={}, status="failed", energy=None, failure_reason="rejected"
            )

    refiner = Reject()
    out, report = refine_selected(load_input(path), xyz, [2.0, 1.0], refiner=refiner)
    assert np.isnan(out).all() and report["selected_candidate_index"] is None
    assert refiner.calls == [1] and report["refiner_calls"] == 1
    out, report = refine_selected(load_input(path), xyz, [np.nan, np.nan], refiner=refiner)
    assert refiner.calls == [1] and report["refiner_calls"] == 0 and np.isnan(out).all()


def test_postprocess_replay_preserves_candidates_and_one_refinement(tmp_path, batch):
    path, xyz = batch
    archive, out = tmp_path / "batch.npz", tmp_path / "first"
    np.savez(archive, G=xyz)
    main(["solve", "--input", str(path), "--starts", str(archive), "--output", str(out)])
    report = json.loads((out / "run.json").read_text())
    assert report["refiner_calls"] == 1
    i = report["selected_candidate_index"]
    with np.load(out / "candidates.npz", allow_pickle=False) as data:
        audit = replay(
            data["smiles"],
            data["coords_2d"],
            data["observed_mask"],
            data["atomic_numbers"],
            data["initial"],
            solved=data["GS"],
            objectives=np.asarray(report["solver_objectives"]),
            eligible=report["solver_stereo_eligible"],
            selected=data["GSR"][i],
            selected_index=i,
        )
    assert audit["same_returned_slot"] and audit["eligibility_changes"] == 0
    assert audit["replayed_refiner_calls"] == 1
    assert audit["max_delta_S"] == audit["max_delta_R"] == audit["max_delta_objective"] == 0


@pytest.mark.parametrize(
    ("smiles", "xyz"),
    [
        ("C[C@H](O)F", [[1.5, 0, 0], [0, 0, 0], [0, 1.5, 0], [0, 0, 1.5]]),
        ("C/C=C/C", [[-0.75, 1.3, 0], [0, 0, 0], [1.34, 0, 0], [2.09, -1.3, 0]]),
    ],
)
def test_orientation_penalty_is_part_of_the_objective(smiles, xyz):
    graph = Chem.MolFromSmiles(smiles)
    fn = geometry_penalty(graph, "cpu", torch.float64)
    x = torch.tensor([xyz, xyz], dtype=torch.float64)
    x[1, -1] *= torch.tensor([1, -1, -1])
    bonds = torch.tensor([[0, 1], [1, 2], [1, 3] if "@" in smiles else [2, 3]])
    target = torch.linalg.vector_norm(x[0, bonds[:, 0]] - x[0, bonds[:, 1]], dim=-1)
    x.requires_grad_()
    values = fn(x, bonds, target)
    assert values[1] > values[0]
    values.sum().backward()
    assert torch.isfinite(x.grad).all()


def test_sdf_keeps_resolved_center_near_margin(tmp_path):
    # An eight-place round trip retains which side of the volume threshold this site lies on.
    xyz = np.array([[2, 0, 0], [0, 0, 0], [0, 2, 0], [-1.2, -1.6, 0.060035]], float)
    molecule = MoleculeInput("C[C@H](O)F", xyz[:, :2], [6, 6, 8, 9])
    checker = TetrahedralCheck(molecule.to_rdkit_mol())
    assert checker.passing(xyz).all() and not checker.passing(np.round(xyz, 4)).all()
    path = tmp_path / "selected.sdf"
    write_sdf(path, molecule, xyz[None], screened=True)
    sdf = Chem.SDMolSupplier(str(path), removeHs=False)[0]
    readback = sdf.GetConformer().GetPositions()
    assert checker.passing(readback).all()
    np.testing.assert_allclose(readback, xyz, rtol=0, atol=5.01e-9)
    failed = tmp_path / "invalid.sdf"
    with pytest.raises(RuntimeError, match="stereochemical"):
        write_sdf(failed, molecule, np.round(xyz, 4)[None], screened=True)
    assert not failed.exists()
