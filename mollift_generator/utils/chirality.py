"""Separate the original Generator parity transform from coordinate validation."""

from __future__ import annotations

import numpy as np
from rdkit.Chem import FindMolChiralCenters
from rdkit.Chem.rdchem import ChiralType

CHIRALITY = {
    ChiralType.CHI_TETRAHEDRAL_CW: -1.0,
    ChiralType.CHI_TETRAHEDRAL_CCW: 1.0,
    ChiralType.CHI_UNSPECIFIED: 0.0,
    ChiralType.CHI_OTHER: 0.0,
}


def get_chiral_centers_from_mol(mol) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return only four-neighbor centers used by the original z transform."""
    chiral_index = []
    chiral_nbr_index = []
    chiral_tag = []
    for i, atom in enumerate(mol.GetAtoms()):
        tag = CHIRALITY.get(atom.GetChiralTag(), 0.0)
        if tag != 0 and len(atom.GetNeighbors()) == 4:
            chiral_index.append(i)
            chiral_nbr_index.extend(n.GetIdx() for n in atom.GetNeighbors())
            chiral_tag.append(tag)
    if not chiral_index:
        return (
            np.array([], dtype=np.int32),
            np.array([], dtype=np.int32),
            np.array([], dtype=np.float32),
        )
    return (
        np.array(chiral_index, dtype=np.int32),
        np.array(chiral_nbr_index, dtype=np.int32),
        np.array(chiral_tag, dtype=np.float32),
    )


def signed_volume(local_coords: np.ndarray) -> np.ndarray:
    """Signed volume for ordered neighbor coordinates [C, 4, 3]."""
    v1 = local_coords[:, 0] - local_coords[:, 3]
    v2 = local_coords[:, 1] - local_coords[:, 3]
    v3 = local_coords[:, 2] - local_coords[:, 3]
    cp = np.cross(v2, v3)
    return np.sign(np.sum(v1 * cp, axis=-1))


def switch_parity_of_pos(
    pos: np.ndarray,
    chiral_nbr_index: np.ndarray,
    chiral_tag: np.ndarray,
) -> np.ndarray:
    """Flip z-axis if all chiral centers have wrong parity (dit_mc behavior)."""
    if chiral_nbr_index.size == 0:
        return pos
    nbr = chiral_nbr_index.reshape(-1, 4)
    sv = signed_volume(pos[nbr])
    z_flip = sv * chiral_tag
    node_factor = -1.0 if (z_flip == -1.0).all() else 1.0
    flip_mat = np.diag([1.0, 1.0, node_factor])
    return pos @ flip_mat.T


def correct_chirality(pos: np.ndarray, mol) -> np.ndarray:
    """Apply chirality correction to coordinates [N, 3]."""
    _, chiral_nbr_index, chiral_tag = get_chiral_centers_from_mol(mol)
    return switch_parity_of_pos(pos, chiral_nbr_index, chiral_tag)


REFLECT_Z = np.array([1.0, 1.0, -1.0])


def chirality_correct(pos: np.ndarray, mol) -> tuple[np.ndarray, dict]:
    """Keep the trained Generator's coordinate convention and audit its output.

    A global depth reflection is the pre-existing four-neighbor preprocessing
    step. The post-transform report independently tests *all* tagged tetrahedra,
    including implicit hydrogens, plus specified double bonds. The Solver handles
    local errors. An unassigned or flat center cannot pass this validation.
    """
    from mollift_solver.stereo import stereo_report

    _, neighbors, tags = get_chiral_centers_from_mol(mol)
    corrected = pos
    reflected = False
    if tags.size:
        parity = signed_volume(pos[neighbors.reshape(-1, 4)]) * tags
        reflected = bool((parity == -1.0).all())
        if reflected:
            corrected = pos * REFLECT_Z
    report = stereo_report(mol, corrected)
    report["depth_transform"] = dict(n_four_neighbor_centers=int(tags.size),
                                     reflected=reflected)
    return corrected, report


CHIRALITY_FEATURE_DIM = 3


def chirality_onehot_from_mol(mol) -> np.ndarray:
    """Per-atom [cw, ccw, is_stereocenter] from a mol that carries chiral tags.

    Works for both label sources: a mol with tags set from ``AssignStereochemistryFrom3D``
    (training) and a mol parsed from an isomeric SMILES (inference). Atom order is the mol
    order, identical to featurization, so the feature aligns with ``atom_features``.
    """
    n = mol.GetNumAtoms()
    feat = np.zeros((n, CHIRALITY_FEATURE_DIM), dtype=np.float32)
    for idx, _ in FindMolChiralCenters(
        mol, includeUnassigned=True, useLegacyImplementation=False
    ):
        feat[idx, 2] = 1.0  # is_stereocenter (graph-potential)
    for atom in mol.GetAtoms():
        tag = atom.GetChiralTag()
        i = atom.GetIdx()
        if tag == ChiralType.CHI_TETRAHEDRAL_CW:
            feat[i, 0] = 1.0
            feat[i, 2] = 1.0
        elif tag == ChiralType.CHI_TETRAHEDRAL_CCW:
            feat[i, 1] = 1.0
            feat[i, 2] = 1.0
    return feat
