"""
Dataset utilities for Graphormer-RT.

Loads RepoRT data from processed npz files + per-dataset metadata TSVs.
Supports multi-dataset pretraining and single-dataset fine-tuning with 5-fold CV.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    from tqdm import tqdm as _tqdm
except ImportError:
    _tqdm = None

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from timp.data.utils import (
    canonicalize_and_dedup,
    load_smiles_and_rt,
)
from timp.models.chrom_encoder import ChromEncoder, build_chrom_feature_map
from timp.models.graphormer_features import smiles_to_graph_data


class GraphormerRTDataset(Dataset):
    """
    Dataset for Graphormer-RT.

    Each item: (graph_data_dict, rt_normalized, chrom_float, chrom_int)
    where chrom_float/int are fixed per dataset (same for all molecules in one dataset).
    """

    def __init__(
        self,
        smiles_list: List[str],
        rt_array: np.ndarray,
        chrom_float: np.ndarray,   # (TOTAL_FLOAT_DIM,)
        chrom_int: np.ndarray,     # (TOTAL_INT_DIM,)
        rt_mean: float = 0.0,
        rt_std: float = 1.0,
        indices: Optional[np.ndarray] = None,
    ):
        if indices is not None:
            smiles_list = [smiles_list[i] for i in indices]
            rt_array = rt_array[indices]

        self.smiles = smiles_list
        self.rt_norm = (rt_array - rt_mean) / (rt_std + 1e-8)
        self.rt_raw = rt_array
        self.chrom_float = torch.tensor(chrom_float, dtype=torch.float32)
        self.chrom_int = torch.tensor(chrom_int, dtype=torch.float32)

        # Pre-convert molecules to graph dicts (cache)
        self.graphs = []
        self.valid_mask = []
        smi_iter = _tqdm(smiles_list, desc="parsing graphs", leave=False) if _tqdm else smiles_list
        for smi in smi_iter:
            g = smiles_to_graph_data(smi)
            self.graphs.append(g)
            self.valid_mask.append(g is not None)

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, idx):
        return (
            self.graphs[idx],
            float(self.rt_norm[idx]),
            self.chrom_float,
            self.chrom_int,
        )


def collate_fn(batch):
    """
    Collate a batch of (graph_dict, rt, chrom_float, chrom_int) tuples.
    Filters out None graphs.
    Returns: (graphs, rts, chrom_floats, chrom_ints) where None-graph items are removed.
    """
    valid = [(g, rt, cf, ci) for (g, rt, cf, ci) in batch if g is not None]
    if not valid:
        return None, None, None, None
    graphs, rts, cfs, cis = zip(*valid)
    return (
        list(graphs),
        torch.tensor(rts, dtype=torch.float32),
        torch.stack(cfs),
        torch.stack(cis),
    )


def build_pretrain_pool(
    mode: str,           # "rp" or "hilic"
    exclude_ids: List[str],
    repo_rt_root: str,
    data_dir: str,       # unused — kept for API compatibility
    max_per_ds: int = 0, # cap per-dataset compounds (0 = no cap)
) -> Tuple[List[str], np.ndarray, Dict[str, Tuple]]:
    """
    Build the pretraining pool for a given mode (RP or HILIC).

    Scans repo_rt_root for all dataset directories that have an info.tsv
    (authoritative method.type: "RP" or "HILIC") and an rtdata TSV.
    No graph NPZ files required.

    Returns:
      all_smiles: flat list of SMILES across all pool datasets
      all_rt: flat array of RT values
      chrom_feats: {dataset_id: (float_feats, int_feats)}
      dataset_labels: dataset ID per compound
    """
    import glob as _glob
    import pandas as pd
    from timp.models.chrom_encoder import build_chrom_feature_map

    exclude_set = set(exclude_ids)
    target_mode = mode.upper()  # "RP" or "HILIC"

    # Scan all per-dataset directories for info.tsv (authoritative mode label)
    info_files = _glob.glob(os.path.join(repo_rt_root, "*", "*_info.tsv"))

    pool_ids = []   # list of (did, rtdata_tsv_path)
    for info_path in sorted(info_files):
        numeric_id = os.path.basename(info_path).split("_info")[0]   # "0027"
        did = f"report{numeric_id}"                                    # "report0027"
        if did in exclude_set:
            continue
        # Read method.type from info.tsv (column 3, row 2)
        try:
            info_df = pd.read_csv(info_path, sep="\t", nrows=1)
            method_type = str(info_df["method.type"].iloc[0]).strip().upper()
        except Exception:
            continue
        if method_type != target_mode:
            continue
        # Find the rtdata TSV
        rtdata_pattern = os.path.join(
            os.path.dirname(info_path),
            f"{numeric_id}_rtdata_isomeric_success.tsv"
        )
        rtdata_files = _glob.glob(rtdata_pattern)
        if not rtdata_files:
            continue
        pool_ids.append((did, rtdata_files[0]))

    if not pool_ids:
        print(f"[dataset] WARNING: no {target_mode} pool datasets found (excluding {len(exclude_ids)} targets)")
        return [], np.array([], dtype=np.float32), {}, []

    print(f"[dataset] {target_mode} pool: {len(pool_ids)} datasets (excl. {len(exclude_ids)} targets)")

    all_smiles, all_rt_list, dataset_labels = [], [], []
    ds_iter = _tqdm(pool_ids, desc=f"loading {target_mode} pool", leave=False) if _tqdm else pool_ids
    for did, tsv_path in ds_iter:
        try:
            df = pd.read_csv(tsv_path, sep="\t")
            smiles_col = "smiles.std" if "smiles.std" in df.columns else "smiles"
            rt_col = "rt" if "rt" in df.columns else "RT"
            df = df[[smiles_col, rt_col]].dropna()
            df.columns = ["smiles", "rt"]
            df["rt"] = pd.to_numeric(df["rt"], errors="coerce")
            df = df.dropna(subset=["rt"])
            smiles_list = df["smiles"].tolist()
            rt_array = df["rt"].values.astype(np.float32)
        except Exception as e:
            print(f"[dataset] WARNING: failed to load {tsv_path}: {e}")
            continue
        canon_smiles, canon_rt, _ = canonicalize_and_dedup(smiles_list, rt_array)
        if max_per_ds and len(canon_smiles) > max_per_ds:
            rng = np.random.RandomState(42)
            idx = rng.choice(len(canon_smiles), max_per_ds, replace=False)
            idx.sort()
            canon_smiles = [canon_smiles[i] for i in idx]
            canon_rt = canon_rt[idx]
        all_smiles.extend(canon_smiles)
        all_rt_list.extend(canon_rt.tolist())
        dataset_labels.extend([did] * len(canon_smiles))

    all_rt = np.array(all_rt_list, dtype=np.float32)

    # Build chrom feature map for all pool datasets
    pool_dataset_ids = [did for did, _ in pool_ids]
    chrom_feats = build_chrom_feature_map(pool_dataset_ids, repo_rt_root)

    return all_smiles, all_rt, chrom_feats, dataset_labels


class MultiDatasetPool(Dataset):
    """
    Multi-dataset pretraining pool for Graphormer-RT.
    Each item has its own chromatographic embedding (from its source dataset).
    """

    def __init__(
        self,
        smiles_list: List[str],
        rt_array: np.ndarray,
        dataset_labels: List[str],    # dataset ID per compound
        chrom_feat_map: Dict[str, Tuple[np.ndarray, np.ndarray]],
        rt_mean: float = 0.0,
        rt_std: float = 1.0,
        indices: Optional[np.ndarray] = None,
    ):
        from timp.models.chrom_encoder import TOTAL_FLOAT_DIM, TOTAL_INT_DIM

        if indices is not None:
            smiles_list = [smiles_list[i] for i in indices]
            rt_array = rt_array[indices]
            dataset_labels = [dataset_labels[i] for i in indices]

        self.rt_norm = (rt_array - rt_mean) / (rt_std + 1e-8)
        self.rt_raw = rt_array
        self.dataset_labels = dataset_labels

        # Pre-convert to tensors
        chrom_floats, chrom_ints = [], []
        for did in dataset_labels:
            if did in chrom_feat_map:
                cf, ci = chrom_feat_map[did]
            else:
                cf = np.zeros(TOTAL_FLOAT_DIM, dtype=np.float32)
                ci = np.zeros(TOTAL_INT_DIM, dtype=np.float32)
            chrom_floats.append(cf)
            chrom_ints.append(ci)

        self.chrom_floats = [torch.tensor(cf, dtype=torch.float32) for cf in chrom_floats]
        self.chrom_ints = [torch.tensor(ci, dtype=torch.float32) for ci in chrom_ints]

        # Pre-parse molecular graphs
        self.graphs = []
        smi_iter = _tqdm(smiles_list, desc="parsing graphs", leave=False) if _tqdm else smiles_list
        for smi in smi_iter:
            g = smiles_to_graph_data(smi)
            self.graphs.append(g)

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return (
            self.graphs[idx],
            float(self.rt_norm[idx]),
            self.chrom_floats[idx],
            self.chrom_ints[idx],
        )
