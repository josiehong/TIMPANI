"""
Self-contained GNN-RT encoder for Wang 2023 (MDC-ANN) MG feature extraction.

Implements the same architecture as Yang 2021 (Qiong-Yang/GNN-RT):
  - r=1 neighborhood substructure encoding (atom type + neighbor context)
  - 10-layer message-passing GNN (skip + neighbor sum aggregation)
  - Sum readout → 48-dim molecular vector (MG feature)

Fully independent — no imports from yang2021/.

The pretrained model is trained by wang2023/run.py on the D1 in-silico HILIC
dataset (same D1 used by Yang 2021). The 48-dim molecular vector is then
filtered to remove features with >60% zero values (~25 dim), and used as
the "MG" representation in Wang 2023's feature combination scheme.

Reference:
  Yang et al. J. Cheminform. 2021, 13, 67.
  Wang et al. Anal. Chim. Acta 2023, 1254, 341100.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem

# ---------------------------------------------------------------------------
# Atom / bond type vocabularies (r=1 substructure encoding)
# ---------------------------------------------------------------------------

ATOM_TYPES = [
    "C", "N", "O", "S", "F", "Si", "P", "Cl", "Br",
    "Na", "K", "Ca", "Fe", "Co", "Al", "B", "Mg",
    "I", "Se", "H", "other",
]

BOND_TYPES = ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC", "other"]

# ---------------------------------------------------------------------------
# r=1 substructure encoding
# ---------------------------------------------------------------------------

def _atom_symbol(atom) -> str:
    sym = atom.GetSymbol()
    return sym if sym in ATOM_TYPES else "other"


def _bond_type_str(bond) -> str:
    bt = str(bond.GetBondType())
    for name in ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"]:
        if name in bt:
            return name
    return "other"


def mol_to_substructure_keys(mol) -> List[Tuple]:
    """
    For each atom, compute its r=1 substructure key:
      (core_atom_type, sorted_tuple_of_(neighbor_atom_type, bond_type))
    Returns a list of tuples, one per atom.
    """
    keys = []
    for atom in mol.GetAtoms():
        core = _atom_symbol(atom)
        neighbors = []
        for bond in atom.GetBonds():
            nb = bond.GetOtherAtom(atom)
            neighbors.append((_atom_symbol(nb), _bond_type_str(bond)))
        neighbors_sorted = tuple(sorted(neighbors))
        keys.append((core, neighbors_sorted))
    return keys


def build_vocabulary(smiles_list: List[str]) -> Dict[Tuple, int]:
    """
    Build a vocabulary mapping substructure key → integer index.
    Index 0 is reserved for padding/unknown.
    """
    vocab: Dict[Tuple, int] = {}
    idx = 1  # start at 1; 0 = padding
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        for key in mol_to_substructure_keys(mol):
            if key not in vocab:
                vocab[key] = idx
                idx += 1
    return vocab


def mol_to_substructure_indices(mol, vocab: Dict[Tuple, int]) -> List[int]:
    """Map each atom in mol to its vocabulary index (0 if not in vocab)."""
    return [vocab.get(key, 0) for key in mol_to_substructure_keys(mol)]


def save_vocabulary(vocab: Dict[Tuple, int], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # JSON-serialize: convert tuple keys to strings
    serial = {json.dumps(list(k[0:1]) + [list(x) for x in k[1]]): v
              for k, v in vocab.items()}
    with open(path, "w") as f:
        json.dump(serial, f)


def load_vocabulary(path: str) -> Dict[Tuple, int]:
    with open(path) as f:
        serial = json.load(f)
    vocab = {}
    for key_str, v in serial.items():
        parts = json.loads(key_str)
        core = parts[0]
        neighbors = tuple(tuple(x) for x in parts[1:])
        vocab[(core, neighbors)] = v
    return vocab


def vocab_size(vocab: Dict[Tuple, int]) -> int:
    return max(vocab.values()) + 1 if vocab else 1


# ---------------------------------------------------------------------------
# GNN model
# ---------------------------------------------------------------------------

class GNNLayer(nn.Module):
    """
    Single GNN message-passing layer.
    X_i += sum_j(Linear(X_j)) + X_i   (skip connection + neighbor sum)
    """

    def __init__(self, emb_dim: int):
        super().__init__()
        self.linear = nn.Linear(emb_dim, emb_dim, bias=False)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        # x: (N, D)
        # edge_index: (2, E) — src, dst
        if edge_index.shape[1] == 0:
            return x
        src, dst = edge_index[0], edge_index[1]
        msg = self.linear(x[src])  # (E, D)
        agg = torch.zeros_like(x)
        agg.scatter_add_(0, dst.unsqueeze(1).expand_as(msg), msg)
        return x + agg


class GNNRT(nn.Module):
    """
    GNN-RT for molecular graph embedding (Wang 2023 / Yang 2021 architecture).

    Architecture:
      Embedding: nn.Embedding(vocab_size, emb_dim)
      10 × GNNLayer (skip + neighbor sum)
      Readout: sum over atoms → emb_dim vector  (this is the MG feature)
      10 × Linear(emb_dim, emb_dim) + ReLU
      Output: Linear(emb_dim, 1) → predicted RT
    """

    def __init__(
        self,
        vocab_size: int,
        emb_dim: int = 48,
        n_gnn_layers: int = 10,
        n_fc_layers: int = 10,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.gnn_layers = nn.ModuleList(
            [GNNLayer(emb_dim) for _ in range(n_gnn_layers)]
        )
        fc_layers = []
        for _ in range(n_fc_layers):
            fc_layers += [nn.Linear(emb_dim, emb_dim), nn.ReLU()]
        self.fc_layers = nn.Sequential(*fc_layers)
        self.output = nn.Linear(emb_dim, 1)

    def get_mol_vec(
        self,
        subst_indices: torch.Tensor,  # (N,) atom substructure indices
        edge_index: torch.Tensor,     # (2, E) edges
    ) -> torch.Tensor:
        """Extract 48-dim molecular vector (before FC layers)."""
        x = self.embedding(subst_indices)
        for layer in self.gnn_layers:
            x = layer(x, edge_index)
        return x.sum(0)  # sum readout → (emb_dim,)

    def forward(
        self,
        subst_indices: torch.Tensor,  # (N,)
        edge_index: torch.Tensor,     # (2, E)
    ) -> torch.Tensor:
        mol_vec = self.get_mol_vec(subst_indices, edge_index)
        return self.output(self.fc_layers(mol_vec))


# ---------------------------------------------------------------------------
# Batch MG embedding extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_mg_embeddings(
    smiles_list: List[str],
    vocab: Dict[Tuple, int],
    model: GNNRT,
    device: torch.device,
) -> np.ndarray:
    """
    Extract 48-dim GNN-RT molecular vectors for each SMILES.
    Returns np.ndarray of shape (N, emb_dim).
    """
    emb_dim = model.embedding.embedding_dim
    model.eval()
    embeddings = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            embeddings.append(np.zeros(emb_dim, dtype=np.float32))
            continue

        indices = mol_to_substructure_indices(mol, vocab)
        src, dst = [], []
        for bond in mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            src += [i, j]
            dst += [j, i]

        subst_t = torch.tensor(indices, dtype=torch.long, device=device)
        edge_t = torch.tensor([src, dst], dtype=torch.long, device=device) \
            if src else torch.zeros((2, 0), dtype=torch.long, device=device)

        mol_vec = model.get_mol_vec(subst_t, edge_t)
        embeddings.append(mol_vec.cpu().numpy())

    return np.stack(embeddings, axis=0).astype(np.float32)
