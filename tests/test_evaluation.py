"""Regression checks on independent mathematical and input fixtures."""

import csv
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from mollift.cli import main
from mollift.evaluation.geom import _ensemble, _targets
from mollift.evaluation.metrics import best, projection_rmse, proper_rmsd, solver_index
from mollift.evaluation.paired import contrast
from mollift.geom import with_coords


def test_proper_rotation_reflection_and_missing_atoms():
    ref = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0], [0.0, 0.0, 0.0]])
    transformed = ref[:, [2, 0, 1]] + [3, -2, 6]
    transformed[-1] = np.nan
    mirror = transformed * [1, 1, -1]
    mask = np.array([True, True, True, True, False])
    errors = proper_rmsd([transformed, mirror], ref, mask)
    assert errors[0] < 1e-12 and errors[1] > 0.1
    assert proper_rmsd(mirror, ref, mask, allow_reflection=True) < 1e-12
    assert np.isnan(proper_rmsd(transformed, ref))
    with pytest.raises(ValueError, match="mask"):
        proper_rmsd(transformed, ref, np.zeros(5, dtype=bool))


def test_fixed_frame_rmse_per_component():
    xyz = np.array([[1, 2, -50], [3, 4, 60], [99, 99, 0]])
    obs = np.zeros((3, 2))
    assert projection_rmse(xyz, obs, [True, True, False]) == pytest.approx(np.sqrt(30 / 4))
    assert np.isnan(projection_rmse(xyz, obs, [False] * 3))


def test_choice_and_oracle_use_different_information():
    eligible = [False, True, True, True]
    costs = [1.0, 3.0, 3.0, np.nan]
    rmsd = [0.1, 0.3, 0.2, 0.4]
    assert solver_index(costs, eligible) == 1
    assert best(rmsd, eligible) == 0.2
    assert best(rmsd) == 0.1
    assert solver_index(costs, [False] * 4) == -1
    assert best(rmsd, [False] * 4) is None


def test_per_conformer_graph_mapping_and_unscored_slots():
    graph = Chem.MolFromSmiles("CCO")
    other = Chem.MolFromSmiles("COC")
    xyz = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    refs = [with_coords(g, xyz) for g in [graph, other]]
    rows = list(_targets({}, np.stack([xyz, xyz]), np.array([0, 1]), refs, graph, 0.5, True))
    assert [row["k"] for row in rows] == [1, 2, 5, 10] * 2
    assert all(row["recover"] for row in rows[:4])
    assert all(row["rmsd"] is None and not row["recover"] for row in rows[4:])
    incomplete = _ensemble({}, xyz[None], refs, graph, 0.5)
    assert incomplete["cov_r"] == 0 and incomplete["mat_p"] is None


def test_clustered_negative_and_missing_differences():
    groups = {"a": "1", "b": "1", "c": "2", "d": "3"}
    estimates = contrast(dict.fromkeys(groups, 0.0), {"a": 2, "b": 1, "c": 6}, groups)
    assert estimates["difference"] == -3
    assert estimates["n_paired"] == 3 and estimates["clusters"] == 2
    assert estimates["exchanges"] == 4 and estimates["p_two_sided"] == 0.5
    assert estimates["ci_low"] == -6 and estimates["ci_high"] == -1.5
    assert contrast({"a": 1}, {"a": 0}, groups)["p_two_sided"] is None


def test_paired_csv_holm_and_both_groupings(tmp_path: Path):
    p, out = tmp_path / "in.csv", tmp_path / "out.csv"
    p.write_text("id,group,g,gs,r\n1,a,1,0,0\n2,a,1,0,0\n3,b,1,0,\n4,b,1,0,\n")
    main(
        [
            "evaluate",
            "paired",
            "--input",
            str(p),
            "--output",
            str(out),
            "--unit",
            "id",
            "--cluster",
            "id",
            "--cluster",
            "group",
            "--all-pairs",
            "g",
            "gs",
            "r",
        ]
    )
    with out.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 6 and {r["family_size"] for r in rows} == {"4"}
    assert float(rows[0]["p_two_sided"]) == 0.125 and float(rows[0]["p_holm"]) == 0.5
    assert rows[-1]["test"] == "descriptive" and rows[-1]["p_holm"] == ""


def test_long_form_requires_explicit_averaging(tmp_path):
    p, out = tmp_path / "long.csv", tmp_path / "diff.csv"
    p.write_text("target,method,x,y\n1,A,0,1\n1,A,2,3\n1,B,0,2\n1,B,0,2\n")
    cmd = [
        "evaluate",
        "paired",
        "--input",
        str(p),
        "--output",
        str(out),
        "--unit",
        "target",
        "--arm",
        "method",
        "--metric",
        "x",
        "--metric",
        "y",
        "--compare",
        "A",
        "B",
    ]
    with pytest.raises(SystemExit):
        main(cmd)
    main(cmd + ["--average-repeats"])
    with out.open() as stream:
        assert [float(r["difference"]) for r in csv.DictReader(stream)] == [1.0, 0.0]


def test_projection_ranking_keeps_failed_slots_and_proper_rotations():
    from scipy.spatial.transform import Rotation
    from mollift.evaluation.orientation import rank_starts

    rng = np.random.default_rng(245)
    source = rng.normal(size=(12, 3))
    rotated = source @ Rotation.from_rotvec([0.3, 0.1, -0.2]).as_matrix()
    observed = np.ones(12, dtype=bool)
    observed[-1] = False
    xy = rotated[:, :2] + [2.0, 1.0]
    xy[-1] = 0
    invalid = np.full_like(source, np.nan)
    starts = np.stack([invalid, source * 2, source, source])
    slot, error = rank_starts(starts, xy, observed)
    assert slot == 2 and error < 1e-10
    assert rank_starts([invalid], xy, observed) == (None, None)


def test_periodic_rama_grid():
    from mollift.evaluation.backbone import probability

    grid = np.zeros((180, 180))
    grid[0, 0] = 1
    assert probability(grid, -179, -179) == 1
    assert probability(grid, -180, -180) == probability(grid, 180, 180) == 0.25


def test_backbone_grid_priority():
    from mollift.evaluation.backbone import grid_name

    assert grid_name("GLY", "PRO", 180) == "gly-sym"
    assert grid_name("PRO", "PRO", 89) == "cispro"
    assert grid_name("PRO", "PRO", 90) == "transpro"
    assert grid_name("ILE", "PRO", 180) == "prepro-noGP"
    assert grid_name("VAL", "ALA", 180) == "ileval-nopreP"
    assert grid_name("MSE", "ALA", 180) is None


def test_backbone_angles():
    from mollift.evaluation.backbone import torsion

    origin = np.zeros((3, 3))
    axis = np.repeat([[1.0, 0.0, 0.0]], 3, 0)
    point = np.repeat([[0.0, 1.0, 0.0]], 3, 0)
    end = np.array([[1, 1, 0], [1, -1, 0], [1, 0, 1]], dtype=float)
    assert np.allclose(abs(torsion(point, origin, axis, end)), [0, 180, 90])
    assert np.isnan(torsion(point, origin, origin, end)).all()
