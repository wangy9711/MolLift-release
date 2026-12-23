"""Orientation and distance penalties shared by all Solver starts and steps."""

from itertools import combinations

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import rdDistGeom

from .stereo import double_bond_restraints


def _faces(graph):
    """Oriented faces of each tagged center, including RDKit's bond-order triplet.

    With an explicit fourth ligand, omitting ligand j requires (-1)^(3-j).
    With three explicit ligands, the missing ligand is conventionally last.
    """
    faces, signs = [], []
    for atom in graph.GetAtoms():
        tag = atom.GetChiralTag()
        if tag not in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW):
            continue
        sign = 1 if tag == Chem.ChiralType.CHI_TETRAHEDRAL_CCW else -1
        ns = [n.GetIdx() for n in atom.GetNeighbors()]
        for j, (a, b, c) in enumerate(combinations(ns, 3)):
            faces.append((a, atom.GetIdx(), b, c))
            signs.append(sign * (-1 if j % 2 else 1))
    return faces, signs


def _dot(x, y):
    return (x * y).sum(-1)


def _norm(x):
    return torch.linalg.vector_norm(x, dim=-1).clamp_min(1.0e-8)


def _oriented_volume(x, quads, signs):
    a, c, b, d = quads.unbind(1)
    v, w, u = x[:, a] - x[:, c], x[:, b] - x[:, c], x[:, d] - x[:, c]
    volume = _dot(torch.cross(v, w, dim=-1), u) * signs
    return volume / (_norm(v) * _norm(w) * _norm(u)), volume


def _directions(x, quads, signs):
    a, b, c, d = quads.unbind(1)
    axis = x[:, c] - x[:, b]
    axis = axis / _norm(axis)[..., None]
    p, q = x[:, a] - x[:, b], x[:, d] - x[:, c]
    p = p - _dot(p, axis)[..., None] * axis
    q = q - _dot(q, axis)[..., None] * axis
    return signs * _dot(p, q) / (_norm(p) * _norm(q))


def _pair_bounds(graph):
    """Use topology, never the experimental target, to bound local distances."""
    n = graph.GetNumAtoms()
    i, j = np.triu_indices(n, 1)
    z = np.array([a.GetAtomicNum() for a in graph.GetAtoms()])
    hops = Chem.GetDistanceMatrix(graph)[i, j]
    use = (hops == 2) | ((z[i] != 1) & (z[j] != 1) & (hops > 2))
    i, j, hops = i[use], j[use], hops[use]
    try:
        dm = rdDistGeom.GetMoleculeBoundsMatrix(graph, scaleVDW=True)
    except (RuntimeError, ValueError):
        return np.empty((2, 0), dtype=int), np.empty(0), np.empty(0)
    # Encourage physically separated 1-3 and nonlocal atoms without constraining
    # flexible long-range distances to any particular 3D template.
    low = np.where(hops == 2, 0.89, 0.80) * dm[j, i]
    high = np.where(hops == 2, 1.11 * dm[i, j], np.inf)
    return np.array([i, j]), low, high


def geometry_penalty(graph, device, dtype):
    """Same weights for all inputs. The base loss includes its usual three-neighbor term."""
    faces, signs = _faces(graph)
    ez = double_bond_restraints(graph)
    fi = torch.as_tensor(faces, device=device, dtype=torch.long).reshape(-1, 4)
    fs = torch.as_tensor(signs, device=device, dtype=dtype)
    bi = torch.as_tensor([x[:4] for x in ez], device=device, dtype=torch.long).reshape(-1, 4)
    bs = torch.as_tensor([x[4] for x in ez], device=device, dtype=dtype)
    pairs, lower, upper = _pair_bounds(graph)
    pi, pj = torch.as_tensor(pairs, device=device, dtype=torch.long)
    low = torch.as_tensor(lower, device=device, dtype=dtype)
    high = torch.as_tensor(upper, device=device, dtype=dtype)

    def loss(coords, bonds, targets):
        penalty = coords.new_zeros(len(coords))
        if faces:
            norm, raw = _oriented_volume(coords, fi, fs)
            penalty = penalty + 20.0 * torch.relu(0.12 - norm).square().sum(1)
            penalty = penalty + 3.0 * torch.relu(0.20 - raw).square().sum(1)
        if ez:
            c = _directions(coords, bi, bs)
            penalty = penalty + (2.0 * (1.0 - c) + 6.0 * torch.relu(0.90 - c).square()).sum(1)
        i, j = bonds.unbind(1)
        dist = _norm(coords[:, i] - coords[:, j])
        penalty = penalty + 25.0 * torch.relu((dist - targets).abs() - 0.07).square().sum(1)
        d = _norm(coords[:, pi] - coords[:, pj])
        penalty = penalty + 15.0 * (torch.relu(low - d).square() + torch.relu(d - high).square()).sum(1)
        return penalty

    return loss
