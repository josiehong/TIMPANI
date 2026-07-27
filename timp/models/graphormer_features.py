"""SMILES -> Graphormer-RT feature extractor.

Turns a molecule into the Graphormer's per-node/edge inputs: raw atom features, bond features,
the shortest-path-distance matrix, and node degrees. Split out from the Graphormer-RT architecture
(``graphormer_rt.py``) so featurization and model are separate, mirroring the GNN side
(``gnn_features.py`` / ``gnn.py``).

``smiles_to_graph_data(smi)`` -> dict{atom_feats, edge_index, edge_feats, spd_matrix,
in_degrees, out_degrees, n_atoms} or ``None`` for an un-parseable molecule.

Reference: Stienstra et al. Anal. Chem. 2025, 97, 4461-4472; Ying et al. NeurIPS 2021.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import rdmolops

# ---------------------------------------------------------------------------
# Atom / bond feature dimensions (consistent with RDKit encoding below)
# ---------------------------------------------------------------------------

ATOM_TYPES = [
    "C", "N", "O", "S", "F", "Si", "P", "Cl", "Br", "I",
    "B", "Na", "K", "Ca", "Fe", "As", "Al", "Se", "other",
]

HYBRIDIZATION_TYPES = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
    "other",
]

BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
    "other",
]

CHIRAL_TYPES = [
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
    Chem.rdchem.ChiralType.CHI_OTHER,
]

# Raw atom feature dimension (before projection):
# atom_type (19) + degree (10) + formal_charge (1) + num_Hs (5) + hybridization (6)
# + aromaticity (1) + chiral (4) = 46
ATOM_FEAT_DIM = 19 + 10 + 1 + 5 + 6 + 1 + 4   # = 46

# Raw bond feature dimension:
# bond_type (5) + is_in_ring (1) + is_conjugated (1) + stereo (1) = 8
BOND_FEAT_DIM = 5 + 1 + 1 + 1   # = 8

MAX_DEGREE = 10
MAX_NUM_H = 5
MAX_SPD = 32   # max shortest-path distance; beyond this → clipped to MAX_SPD


# ---------------------------------------------------------------------------
# Feature extraction helpers
# ---------------------------------------------------------------------------

def _onehot(val, choices: list) -> List[float]:
    vec = [0.0] * len(choices)
    if val in choices:
        vec[choices.index(val)] = 1.0
    else:
        vec[-1] = 1.0
    return vec


def mol_atom_features(mol) -> np.ndarray:
    """Extract raw atom features, shape (n_atoms, ATOM_FEAT_DIM)."""
    feats = []
    for atom in mol.GetAtoms():
        f = []
        f += _onehot(atom.GetSymbol(), ATOM_TYPES)
        f += _onehot(min(atom.GetDegree(), MAX_DEGREE - 1), list(range(MAX_DEGREE)))
        f += [float(atom.GetFormalCharge())]
        f += _onehot(min(atom.GetTotalNumHs(), MAX_NUM_H - 1), list(range(MAX_NUM_H)))
        f += _onehot(atom.GetHybridization(), HYBRIDIZATION_TYPES)
        f += [float(atom.GetIsAromatic())]
        f += _onehot(atom.GetChiralTag(), CHIRAL_TYPES)
        feats.append(f)
    return np.array(feats, dtype=np.float32)


def mol_bond_features(mol) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract bond features.
    Returns:
      edge_index: (2, n_edges*2) — both directions
      edge_feats: (n_edges*2, BOND_FEAT_DIM)
      spd_matrix: (n_atoms, n_atoms) shortest-path distances (clipped to MAX_SPD)
    """
    n = mol.GetNumAtoms()
    src_list, dst_list, feat_list = [], [], []

    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        f = []
        f += _onehot(bond.GetBondType(), BOND_TYPES)
        f += [float(bond.IsInRing())]
        f += [float(bond.GetIsConjugated())]
        # stereo (simplified: 0 for no stereo, 1 for E/Z)
        f += [float(bond.GetStereo() != Chem.rdchem.BondStereo.STEREONONE)]
        for s, d in [(i, j), (j, i)]:
            src_list.append(s)
            dst_list.append(d)
            feat_list.append(f)

    edge_index = np.array([src_list, dst_list], dtype=np.int64)
    edge_feats = np.array(feat_list, dtype=np.float32) if feat_list else np.zeros((0, BOND_FEAT_DIM), dtype=np.float32)

    # Shortest-path distance matrix
    spd = np.full((n, n), MAX_SPD, dtype=np.int32)
    try:
        dm = rdmolops.GetDistanceMatrix(mol)
        for i in range(n):
            for j in range(n):
                spd[i, j] = min(int(dm[i, j]), MAX_SPD - 1)
    except Exception:
        pass
    np.fill_diagonal(spd, 0)

    return edge_index, edge_feats, spd


def smiles_to_graph_data(smiles: str):
    """
    Convert a SMILES string to graph data dict.
    Returns None if molecule is invalid.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    atom_feats = mol_atom_features(mol)
    edge_index, edge_feats, spd_matrix = mol_bond_features(mol)

    # Compute degrees from edge_index
    n = mol.GetNumAtoms()
    in_deg = np.zeros(n, dtype=np.int32)
    out_deg = np.zeros(n, dtype=np.int32)
    if edge_index.shape[1] > 0:
        for src, dst in zip(edge_index[0], edge_index[1]):
            out_deg[src] += 1
            in_deg[dst] += 1

    return {
        "atom_feats": atom_feats,      # (N, ATOM_FEAT_DIM)
        "edge_index": edge_index,      # (2, E)
        "edge_feats": edge_feats,      # (E, BOND_FEAT_DIM)
        "spd_matrix": spd_matrix,      # (N, N)
        "in_degrees": in_deg,          # (N,)
        "out_degrees": out_deg,        # (N,)
        "n_atoms": n,
    }


def collate_single_mols(
    batch: list,  # list of (graph_data_dict, rt_float, chrom_emb_np)
    device: torch.device,
):
    """
    Collate a batch of molecules for GraphormerRT.forward() called one molecule at a time
    (no padding needed since we process each independently via a loop).

    Returns list of tensors per molecule + rt tensor.
    """
    graphs, rts, chrom_embs = zip(*batch)
    rt_tensor = torch.tensor(rts, dtype=torch.float32, device=device)
    return list(graphs), rt_tensor, list(chrom_embs)
