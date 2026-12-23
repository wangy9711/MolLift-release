import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from mollift.selection import select_candidate
from mollift_refiner import OpenBabelRefiner, OpenBabelRefinerConfig
from mollift_solver import MoleculeInput, SolverOutput
from mollift_solver.stereo import (
    TetrahedralCheck,
    double_bond_passing,
    double_bond_restraints,
    tetrahedral_restraints,
)


@pytest.mark.parametrize("smiles", ["C[C@H](O)F", "C[C@@H](O)F", "F[C@](Br)(Cl)I", "C[C@H](O)[C@@H](N)F"])
@pytest.mark.parametrize("hydrogens", [False, True])
def test_known_configuration_mirror_and_atom_order(smiles, hydrogens):
    full = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(full, randomSeed=23) == 0
    mol = full if hydrogens else Chem.RemoveHs(full)
    for graph in (mol, Chem.RenumberAtoms(mol, list(reversed(range(mol.GetNumAtoms()))))):
        xyz = graph.GetConformer().GetPositions()
        check = TetrahedralCheck(graph)
        assert check.passing(xyz).all()
        mirror = xyz * [1, 1, -1]
        assert not check.passing(mirror).any()
        flattened = xyz.copy()
        flattened[:, 2] = 0
        assert not check.passing(flattened).any()
        indices, signs = tetrahedral_restraints(graph)
        for (a, center, b, c), sign in zip(indices, signs):
            assert np.sign(np.linalg.det(xyz[[a, b, c]] - xyz[center])) == sign
    assert len(check.atoms) == len(tetrahedral_restraints(mol)[0]) >= 1


def test_mixed_error_and_final_acceptance_without_an_oracle():
    smiles = "C[C@H](O)CC[C@H](O)F"
    mol_h = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol_h, randomSeed=53) == 0
    mol = Chem.RemoveHs(mol_h)
    xyz = mol.GetConformer().GetPositions().copy()
    stereo = TetrahedralCheck(mol)
    assert stereo.passing(xyz).tolist() == [True, True]
    wrong = xyz.copy()
    (a, center, b, c), _ = tetrahedral_restraints(mol)[0]
    normal = np.cross(xyz[b] - xyz[center], xyz[c] - xyz[center])
    normal /= np.linalg.norm(normal)
    wrong[a] -= 2 * normal.dot(xyz[a] - xyz[center]) * normal
    assert stereo.passing(wrong).tolist() == [False, True]
    inp = MoleculeInput(smiles, xyz[:, :2], [a.GetAtomicNum() for a in mol.GetAtoms()])
    refiner = OpenBabelRefiner(OpenBabelRefinerConfig(heavy_steps=0))
    valid = refiner.refine(SolverOutput(inp, xyz, 0, {}))
    assert valid.accepted
    invalid = refiner.refine(SolverOutput(inp, wrong, 0, {}))
    assert not invalid.accepted and invalid.status == "stereochemistry_failed"
    assert invalid.metadata["chirality_violations_after"] == 1
    assert np.array_equal(valid.coords_3d, xyz)


def test_ez_final_acceptance_and_empty_sets():
    smiles = "F/C=C/F"
    mol = Chem.MolFromSmiles(smiles)
    coords = np.array([[-1.0, 1, 0], [0.0, 0, 0], [1.0, 0, 0], [2.0, -1, 0]])
    ez = double_bond_restraints(mol)
    assert not len(TetrahedralCheck(mol).passing(coords))
    assert double_bond_passing(ez, coords).tolist() == [True]
    wrong = coords.copy()
    wrong[-1, 1] = 1
    assert double_bond_passing(ez, wrong).tolist() == [False]
    inp = MoleculeInput(smiles, coords[:, :2], [a.GetAtomicNum() for a in mol.GetAtoms()])
    res = OpenBabelRefiner(OpenBabelRefinerConfig(heavy_steps=0)).refine(SolverOutput(inp, wrong, 0, {}))
    assert not res.accepted and res.metadata["ez_violations_after"] == 1
    xyz = np.stack([coords, wrong])
    assert select_candidate("GS", xyz, [7, 1], stereo_eligible=[True, False]) == 0
    assert select_candidate("GS", xyz, [7, 1], stereo_eligible=[False, False]) is None
