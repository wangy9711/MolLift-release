"""Stereochemical restraints and coordinate checks in the input graph's atom order."""

import numpy as np
from rdkit import Chem

CW = Chem.ChiralType.CHI_TETRAHEDRAL_CW
CCW = Chem.ChiralType.CHI_TETRAHEDRAL_CCW
VOLUME_MARGIN = 0.03  # Dimensionless threshold for a resolved tetrahedral center.


def tetrahedral_restraints(mol):
    """Give the signed triple products expected by the Solver, without a conformer."""
    centers, signs = [], []
    for atom in mol.GetAtoms():
        tag = atom.GetChiralTag()
        if tag == Chem.ChiralType.CHI_UNSPECIFIED:
            continue
        if tag not in (CW, CCW):
            raise ValueError(f"Unsupported chiral tag {tag} at input atom {atom.GetIdx()}")
        neighbors = [other.GetIdx() for other in atom.GetNeighbors()]
        if len(neighbors) not in (3, 4):
            raise ValueError(f"Unexpected number of neighbors at tetrahedral atom {atom.GetIdx()}")
        # RDKit tags follow bond order. For a three-neighbor center the
        # unrepresented fourth ligand is last. Include all four explicit
        # neighbors when computing the parity, even though the loss uses three.
        order = sorted(range(len(neighbors)), key=neighbors.__getitem__)
        odd = sum(i > j for k, i in enumerate(order) for j in order[k + 1:]) % 2
        a, b, c = (neighbors[i] for i in order[:3])
        centers.append((a, atom.GetIdx(), b, c))
        signs.append((1 if tag == CCW else -1) * (-1 if odd else 1))
    return centers, np.asarray(signs, dtype=float)


class TetrahedralCheck:
    """Test each specified center against a new 3D assignment in the input atom order."""

    def __init__(self, mol):
        centers, self.signs = tetrahedral_restraints(mol)
        self.indices = np.asarray(centers, dtype=int).reshape(-1, 4)
        self.expected = np.asarray([int(mol.GetAtomWithIdx(c).GetChiralTag()) for _, c, _, _ in centers])
        self.graph = Chem.Mol(mol)
        self.graph.RemoveAllConformers()
        self.graph.AddConformer(Chem.Conformer(mol.GetNumAtoms()), assignId=True)
        self.conf = self.graph.GetConformer()
        self.conf.Set3D(True)
        self.atoms = [self.graph.GetAtomWithIdx(c) for _, c, _, _ in centers]

    def states(self, coords):
        """One state per specified center, +1 correct, -1 inverted, 0 unresolved."""
        if len(self.indices) == 0:
            return np.empty(0, dtype=np.int8)
        a, center, b, c = self.indices.T
        vectors = coords[np.column_stack((a, b, c))] - coords[center, None]
        lengths = np.linalg.norm(vectors, axis=-1)
        unit = vectors / np.maximum(lengths[:, :, None], 1e-12)
        signed_volume = np.linalg.det(unit) * self.signs
        Chem.RemoveStereochemistry(self.graph)
        self.conf.SetPositions(np.ascontiguousarray(coords, dtype=np.float64))
        Chem.AssignAtomChiralTagsFromStructure(self.graph, 0, True)
        inferred = np.asarray([int(atom.GetChiralTag()) for atom in self.atoms])
        valid = lengths.min(axis=1) > 1e-9
        match = (signed_volume >= VOLUME_MARGIN) & valid & (inferred == self.expected)
        inverted = ((signed_volume <= -VOLUME_MARGIN) & valid
                    & np.isin(inferred, [int(CW), int(CCW)]) & (inferred != self.expected))
        return match.astype(np.int8) - inverted.astype(np.int8)

    def passing(self, coords):
        return self.states(coords) == 1


def double_bond_restraints(mol):
    """Use the two stereo-defining substituents of each specified E/Z bond."""
    same = {Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS}
    opposite = {Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOTRANS}
    restraints = []
    for bond in mol.GetBonds():
        stereo = bond.GetStereo()
        if stereo not in same | opposite:
            continue
        outer = list(bond.GetStereoAtoms())
        if len(outer) != 2:
            raise ValueError(f"Missing stereo-defining atoms for input bond {bond.GetIdx()}")
        restraints.append((outer[0], bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), outer[1],
                           1 if stereo in same else -1))
    return restraints


def _double_bond_states(constraints, coords, min_abs_cosine):
    """+1 correct direction, -1 inverted, 0 unresolved."""
    states = np.zeros(len(constraints), dtype=np.int8)
    for i, (left_sub, left, right, right_sub, expected) in enumerate(constraints):
        axis = coords[right] - coords[left]
        length = np.linalg.norm(axis)
        if length <= 1e-12:
            continue
        axis = axis / length
        v, w = coords[left_sub] - coords[left], coords[right_sub] - coords[right]
        v, w = v - v.dot(axis) * axis, w - w.dot(axis) * axis
        scale = np.linalg.norm(v) * np.linalg.norm(w)
        if scale > 1e-12:
            signed = expected * v.dot(w) / scale
            if np.isfinite(signed) and abs(signed) >= min_abs_cosine:
                states[i] = np.sign(signed)
    return states


def double_bond_passing(constraints, coords):
    """The inference gate checks the direction of the projected substituents."""
    return _double_bond_states(constraints, coords, 0.0) == 1


def stereo_report(mol, coords, *, min_abs_cosine=0.0):
    """Read-only check of specified stereochemistry in fixed input atom order."""
    xyz = np.asarray(coords)
    if xyz.shape != (mol.GetNumAtoms(), 3) or not np.isfinite(xyz).all():
        raise ValueError("The diagnostic requires a finite (N,3) structure in input atom order")
    tetra = TetrahedralCheck(mol)
    states = tetra.states(xyz)
    ez = double_bond_restraints(mol)
    bond_states = _double_bond_states(ez, xyz, min_abs_cosine)
    passed = bond_states == 1
    mismatch = int(np.sum(states == -1))
    unresolved = int(np.sum(states == 0))
    if not len(states) and not ez:
        decision = "no_specified_stereo"
    elif mismatch or (bond_states == -1).any():
        decision = "stereo_failed"
    elif unresolved or (bond_states == 0).any():
        decision = "unresolved"
    else:
        decision = "preserved"
    return dict(
        decision=decision,
        n_centers=len(states), n_correct=int(np.sum(states == 1)),
        n_mismatch=mismatch, n_unresolved=unresolved,
        center_atom_indices=tetra.indices[:, 1].tolist(), center_states=states.tolist(),
        n_double_bonds=len(ez), n_double_bonds_failed=int(np.sum(~passed)),
        double_bond_atom_indices=[[int(x[1]), int(x[2])] for x in ez],
        n_double_bonds_unresolved=int(np.sum(bond_states == 0)),
        double_bond_pass=passed.tolist(),
        all_specified_pass=bool((states == 1).all() and passed.all()),
    )
