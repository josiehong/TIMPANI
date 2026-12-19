"""SMILES -> molecular graph featurizer for the pure-PyTorch GNN backbones (no DGL).

Reproduces the atom/bond features of ``scripts/preprocess_graph.py::_process_molecule`` exactly
(same constant lists, same concatenation order, same one-hot drops), so a GNN backbone here sees
input features identical to the NPZ graphs ``preprocess_graph.py`` writes. Returns an adjacency as ``edge_index``
(2, E) for pure-torch message passing rather than DGL src/dst arrays.

``smiles_to_gnn_graph(smi)`` -> dict{node_attr (N,Dn) f32, edge_attr (E,De) f32, edge_index (2,E)
int64, n_node int} or ``None`` for un-parseable / unusual-atom molecules (graceful skip, matching
``smiles_to_graph_data``).

Features from Kwon et al., Anal. Chem. 2023, 95, 17273-17283
(https://github.com/seokhokang/retention_time_gnn)."""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
from rdkit import Chem, RDConfig, rdBase
from rdkit.Chem import ChemicalFeatures

rdBase.DisableLog("rdApp.*")

# --- feature vocabularies (identical to scripts/preprocess_graph.py) -----------
ATOM_LIST = ["H", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I"]
CHARGE_LIST = [1, -1, 0]
DEGREE_LIST = [1, 2, 3, 4, 0]
VALENCE_LIST = [1, 2, 3, 4, 5, 6, 0]
HYBRIDIZATION_LIST = ["SP", "SP2", "SP3", "S"]
HYDROGEN_LIST = [1, 2, 3, 0]
RINGSIZE_LIST = [3, 4, 5, 6, 7, 8]
BOND_LIST = ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"]

_FACTORY = ChemicalFeatures.BuildFeatureFactory(
    os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
)


def _da(mol):
    D, A = [], []
    for feat in _FACTORY.GetFeaturesForMol(mol):
        if feat.GetFamily() == "Donor":
            D.append(feat.GetAtomIds()[0])
        if feat.GetFamily() == "Acceptor":
            A.append(feat.GetAtomIds()[0])
    return D, A


def _chirality(atom):
    if atom.HasProp("Chirality"):
        return [atom.GetProp("Chirality") == "Tet_CW", atom.GetProp("Chirality") == "Tet_CCW"]
    return [0, 0]


def _stereo(bond):
    if bond.HasProp("Stereochemistry"):
        return [bond.GetProp("Stereochemistry") == "Bond_Cis",
                bond.GetProp("Stereochemistry") == "Bond_Trans"]
    return [0, 0]


def _set_stereo(mol):
    for el in Chem.FindPotentialStereo(mol):
        if str(el.type) == "Atom_Tetrahedral" and str(el.specified) == "Specified":
            mol.GetAtomWithIdx(el.centeredOn).SetProp("Chirality", str(el.descriptor))
        elif str(el.type) == "Bond_Double" and str(el.specified) == "Specified":
            mol.GetBondWithIdx(el.centeredOn).SetProp("Stereochemistry", str(el.descriptor))
    return mol


def smiles_to_gnn_graph(smi: str) -> Optional[dict]:
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        mol = _set_stereo(mol)
        if "." in Chem.MolToSmiles(mol):
            return None
        mol = Chem.RemoveHs(mol)
        n_node = mol.GetNumAtoms()
        if n_node == 0:
            return None
        n_edge = mol.GetNumBonds() * 2
        D_list, A_list = _da(mol)

        atom_features = {
            "symbol": np.eye(len(ATOM_LIST))[[ATOM_LIST.index(a.GetSymbol()) for a in mol.GetAtoms()]],
            "charge": np.eye(len(CHARGE_LIST))[[CHARGE_LIST.index(a.GetFormalCharge()) for a in mol.GetAtoms()]][:, :-1],
            "degree": np.eye(len(DEGREE_LIST))[[DEGREE_LIST.index(a.GetDegree()) for a in mol.GetAtoms()]][:, :-1],
            "hybridization": np.eye(len(HYBRIDIZATION_LIST))[[HYBRIDIZATION_LIST.index(str(a.GetHybridization())) for a in mol.GetAtoms()]][:, :-1],
            "hydrogen": np.eye(len(HYDROGEN_LIST))[[HYDROGEN_LIST.index(a.GetTotalNumHs(includeNeighbors=True)) for a in mol.GetAtoms()]][:, :-1],
            "valence": np.eye(len(VALENCE_LIST))[[VALENCE_LIST.index(a.GetTotalValence()) for a in mol.GetAtoms()]][:, :-1],
            "DA": np.array([[(j in D_list), (j in A_list)] for j in range(n_node)]),
            "chirality": np.array([_chirality(a) for a in mol.GetAtoms()]),
            "ring_size": np.array([[a.IsInRingSize(s) for s in RINGSIZE_LIST] for a in mol.GetAtoms()]),
            "aromatic": np.array([[a.GetIsAromatic(), a.IsInRing()] for a in mol.GetAtoms()]),
        }
        node_attr = np.concatenate(list(atom_features.values()), axis=1).astype(np.float32)

        if n_edge > 0:
            bond_features = {
                "type": np.eye(len(BOND_LIST))[[BOND_LIST.index(str(b.GetBondType())) for b in mol.GetBonds()]],
                "stereo": np.array([_stereo(b) for b in mol.GetBonds()]),
                "properties": [[b.IsInRing(), b.GetIsConjugated()] for b in mol.GetBonds()],
            }
            edge_attr = np.concatenate(list(bond_features.values()), axis=1)
            edge_attr = np.vstack([edge_attr, edge_attr]).astype(np.float32)
            loc = np.array([[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in mol.GetBonds()])
            src = np.hstack([loc[:, 0], loc[:, 1]])
            dst = np.hstack([loc[:, 1], loc[:, 0]])
            edge_index = np.stack([src, dst]).astype(np.int64)
        else:
            edge_attr = np.zeros((0, len(BOND_LIST) + 4), dtype=np.float32)
            edge_index = np.zeros((2, 0), dtype=np.int64)

        return {"node_attr": node_attr, "edge_attr": edge_attr,
                "edge_index": edge_index, "n_node": int(n_node)}
    except Exception:
        return None


# feature dims, probed once from benzene so the driver can size the model without hard-coding
_probe = smiles_to_gnn_graph("c1ccccc1")
NODE_FEAT_DIM = int(_probe["node_attr"].shape[1]) if _probe is not None else 41
EDGE_FEAT_DIM = int(_probe["edge_attr"].shape[1]) if _probe is not None else 8
