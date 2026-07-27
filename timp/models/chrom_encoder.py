"""
Chromatographic parameter encoder for Graphormer-RT.

Two separate pre-graph encoders:
  - IntEncoder: processes integer / one-hot features (mobile phase additives, column manufacturer, USP code)
  - FloatEncoder: processes float features (gradient times/%B, column dimensions, pH, temperature, flow rate)

Each projects inputs through two linear layers → 256 → 512 (ReLU + dropout p=0.05).
The two outputs are summed and stored in the global chromatography node.

Reference: Stienstra et al. Anal. Chem. 2025, 97, 4461–4472.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Additive / manufacturer / USP-code vocabularies (from paper Table 1 / code)
# ---------------------------------------------------------------------------

MOBILE_PHASE_ADDITIVES = [
    "formic_acid",
    "acetic_acid",
    "tfa",       # trifluoroacetic acid
    "ammonia",
    "ammonium_acetate",
    "ammonium_formate",
    "ammonium_bicarbonate",
    "tea",       # triethylamine
    "water",
    "methanol",
    "acetonitrile",
    "isopropanol",
    "other",
]

COLUMN_MANUFACTURERS = [
    "waters",
    "agilent",
    "phenomenex",
    "thermo",
    "merck",
    "shimadzu",
    "sigma_aldrich",
    "other",
]

# USP codes relevant to RP-LC and HILIC
USP_CODES = [
    "L1",   # C18
    "L7",   # C8
    "L11",  # Phenyl
    "L43",  # C18, specialty
    "L60",  # HILIC
    "L66",  # BEH amide HILIC
    "L114", # ZIC-HILIC
    "L68",  # HSS T3
    "L85",  # BEH C18
    "L10",  # Cyano
    "other",
]

# Sizes for one-hot blocks
N_ADDITIVES = len(MOBILE_PHASE_ADDITIVES)    # per channel A and B → 2×N
N_MANUFACTURERS = len(COLUMN_MANUFACTURERS)
N_USP_CODES = len(USP_CODES)

# ---------------------------------------------------------------------------
# Feature extraction from metadata row
# ---------------------------------------------------------------------------

def _safe_float(val, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


# RepoRT eluent column suffix (eluent.<A|B>.<suffix>) -> our additive/solvent vocabulary
_ELUENT_FIELD = {
    "water": "h2o", "methanol": "meoh", "acetonitrile": "acn", "isopropanol": "iproh",
    "formic_acid": "formic", "acetic_acid": "acetic", "tfa": "trifluoroacetic",
    "ammonia": "nh4oh", "ammonium_acetate": "nh4ac", "ammonium_formate": "nh4form",
    "ammonium_bicarbonate": "nh4bicarb", "tea": "trieth",
}


def _channel_additive_multihot(row: pd.Series, channel: str) -> np.ndarray:
    """Multi-hot the solvents/additives present in eluent channel A or B, read from RepoRT's
    per-component composition fields (eluent.<channel>.<component> > 0)."""
    vec = np.zeros(N_ADDITIVES, dtype=np.float32)
    any_set = False
    for i, name in enumerate(MOBILE_PHASE_ADDITIVES):
        suffix = _ELUENT_FIELD.get(name)
        if suffix and _safe_float(row.get(f"eluent.{channel}.{suffix}", 0.0), 0.0) > 0:
            vec[i] = 1.0
            any_set = True
    if not any_set:
        vec[MOBILE_PHASE_ADDITIVES.index("other")] = 1.0
    return vec


def _manufacturer_onehot(col_name: Optional[str]) -> np.ndarray:
    vec = np.zeros(N_MANUFACTURERS, dtype=np.float32)
    if not col_name or pd.isna(col_name):
        vec[COLUMN_MANUFACTURERS.index("other")] = 1.0
        return vec
    s = str(col_name).lower()
    for i, name in enumerate(COLUMN_MANUFACTURERS):
        if name.replace("_", " ") in s:
            vec[i] = 1.0
            return vec
    vec[COLUMN_MANUFACTURERS.index("other")] = 1.0
    return vec


def _usp_onehot(usp_code: Optional[str]) -> np.ndarray:
    vec = np.zeros(N_USP_CODES, dtype=np.float32)
    if not usp_code or pd.isna(usp_code):
        vec[USP_CODES.index("other")] = 1.0
        return vec
    s = str(usp_code).strip()
    if s in USP_CODES:
        vec[USP_CODES.index(s)] = 1.0
    else:
        vec[USP_CODES.index("other")] = 1.0
    return vec


def _gradient_points(gradient: Optional[np.ndarray], row: pd.Series) -> List[float]:
    """start_%B + 3 (t, %B) points describing the gradient shape.

    Primary source is the full profile from {id}_gradient.tsv (gradient=[[t, %B], ...]); the 3 points
    are %B interpolated at 1/3, 2/3, 1 of the run so the encoding is fixed-length regardless of how
    many rows the program has. Falls back to the metadata gradient.start.B / gradient.end.B (a linear
    2-point approximation) when the profile file is absent."""
    if gradient is not None and len(gradient) >= 2:
        t, b = gradient[:, 0], gradient[:, 1]
        t_max = float(t[-1])
        start_b = float(b[0])
        pts = [start_b]
        for frac in (1.0 / 3, 2.0 / 3, 1.0):
            tq = t_max * frac
            pts.extend([tq, float(np.interp(tq, t, b))])
        return pts
    # fallback: linear start->end over the (unknown) run time from metadata fields
    start_b = _safe_float(row.get("gradient.start.B", 0.0), 0.0)
    end_b = _safe_float(row.get("gradient.end.B", start_b), start_b)
    return [start_b, 0.0, start_b, 0.0, (start_b + end_b) / 2, 0.0, end_b]


def _parse_gradient(row: pd.Series, gradient: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns (float_feats, int_feats) describing the gradient program.

    Float features (9): start_%B, (t1,%B1), (t2,%B2), (t3,%B3), pH_A, pH_B
    Int features: additive/solvent multi-hot for channel A (N_ADDITIVES) + channel B (N_ADDITIVES)
    """
    float_pts = _gradient_points(gradient, row)                      # length 7
    ph_a = _safe_float(row.get("eluent.A.pH", 7.0), 7.0)
    ph_b = _safe_float(row.get("eluent.B.pH", 7.0), 7.0)
    float_feats = np.array(float_pts + [ph_a, ph_b], dtype=np.float32)  # length 9

    add_a = _channel_additive_multihot(row, "A")
    add_b = _channel_additive_multihot(row, "B")
    int_feats = np.concatenate([add_a, add_b])                       # length 2*N_ADDITIVES

    return float_feats.astype(np.float32), int_feats.astype(np.float32)


def _parse_column(row: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns (float_feats, int_feats) describing the column (RepoRT dot-schema metadata).

    Float features (6): [length_mm, id_mm, particle_size_um, dead_time_min, temp_K, flow_rate_mL_min]
    Int/one-hot: manufacturer one-hot (from column.name) + USP code one-hot (column.usp.code)
    """
    length = _safe_float(row.get("column.length", 100.0), 100.0)
    col_id = _safe_float(row.get("column.id", 2.1), 2.1)
    particle = _safe_float(row.get("column.particle.size", 1.7), 1.7)
    dead_vol = _safe_float(row.get("column.t0", 0.5), 0.5)
    temp = _safe_float(row.get("column.temperature", 40.0), 40.0)
    temp_k = temp + 273.15 if temp < 200 else temp  # convert C→K
    flow = _safe_float(row.get("column.flowrate", 0.4), 0.4)

    float_feats = np.array([length, col_id, particle, dead_vol, temp_k, flow], dtype=np.float32)

    mfr_oh = _manufacturer_onehot(str(row.get("column.name", "")))
    usp_oh = _usp_onehot(str(row.get("column.usp.code", "")))
    int_feats = np.concatenate([mfr_oh, usp_oh])  # length N_MANUFACTURERS + N_USP_CODES

    return float_feats.astype(np.float32), int_feats.astype(np.float32)


# ---------------------------------------------------------------------------
# Dimensions
# ---------------------------------------------------------------------------

GRAD_FLOAT_DIM = 9          # start_%B + 3×(t,B) + pH_A + pH_B
GRAD_INT_DIM = 2 * N_ADDITIVES
COL_FLOAT_DIM = 6
COL_INT_DIM = N_MANUFACTURERS + N_USP_CODES

TOTAL_FLOAT_DIM = GRAD_FLOAT_DIM + COL_FLOAT_DIM  # 15
TOTAL_INT_DIM = GRAD_INT_DIM + COL_INT_DIM         # 2*13 + 8 + 11 = 45


def extract_chrom_features(row: pd.Series, gradient: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract combined (float_feats, int_feats) from a RepoRT metadata row (+ optional gradient
    profile array [[t, %B], ...] from load_gradient_profile). Returns arrays of shape
    (TOTAL_FLOAT_DIM,) and (TOTAL_INT_DIM,). Prefer get_chrom_features(), which loads the gradient.
    """
    grad_f, grad_i = _parse_gradient(row, gradient)
    col_f, col_i = _parse_column(row)
    return (
        np.concatenate([grad_f, col_f]).astype(np.float32),
        np.concatenate([grad_i, col_i]).astype(np.float32),
    )


# ---------------------------------------------------------------------------
# Neural network encoders
# ---------------------------------------------------------------------------

class ChromIntEncoder(nn.Module):
    """Encoder for integer / one-hot chromatography features."""

    def __init__(self, input_dim: int = TOTAL_INT_DIM, hidden: int = 256, out_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(hidden, out_dim),
            nn.ReLU(),
            nn.Dropout(0.05),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ChromFloatEncoder(nn.Module):
    """Encoder for float chromatography features."""

    def __init__(self, input_dim: int = TOTAL_FLOAT_DIM, hidden: int = 256, out_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(hidden, out_dim),
            nn.ReLU(),
            nn.Dropout(0.05),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ChromEncoder(nn.Module):
    """
    Combined chromatography encoder.
    Produces a single embedding by summing outputs of IntEncoder and FloatEncoder.
    """

    def __init__(self, out_dim: int = 512):
        super().__init__()
        self.int_encoder = ChromIntEncoder(TOTAL_INT_DIM, 256, out_dim)
        self.float_encoder = ChromFloatEncoder(TOTAL_FLOAT_DIM, 256, out_dim)

    def forward(
        self,
        int_feats: torch.Tensor,    # (B, TOTAL_INT_DIM)
        float_feats: torch.Tensor,  # (B, TOTAL_FLOAT_DIM)
    ) -> torch.Tensor:              # (B, out_dim)
        return self.int_encoder(int_feats) + self.float_encoder(float_feats)


# ---------------------------------------------------------------------------
# Metadata loading helpers
# ---------------------------------------------------------------------------

def load_dataset_metadata(dataset_id: str, repo_rt_root: str) -> Optional[pd.Series]:
    """
    Load the first metadata row for a given dataset ID from its TSV file.
    Returns None if not found.
    """
    import glob as _glob

    # Try numeric id (e.g. "0263" from "report0263") with both suffixed and flat dirs
    id_str = dataset_id.replace("report", "").zfill(4)
    for dir_pattern in (f"{id_str}_*", id_str):
        pattern = os.path.join(repo_rt_root, dir_pattern, f"{id_str}_metadata.tsv")
        matches = _glob.glob(pattern)
        if matches:
            break

    if not matches:
        # fall back to full dataset_id patterns
        for dir_pattern in (f"{dataset_id}_*", f"*{dataset_id}*"):
            pattern = os.path.join(repo_rt_root, dir_pattern, f"*metadata.tsv")
            matches = _glob.glob(pattern)
            if matches:
                break
    if not matches:
        return None

    tsv_path = matches[0]
    df = pd.read_csv(tsv_path, sep="\t", nrows=1)
    return df.iloc[0]


def load_gradient_profile(dataset_id: str, repo_rt_root: str) -> Optional[np.ndarray]:
    """Load the gradient program from {id}_gradient.tsv as an array [[t_min, %B], ...] (sorted by
    time). Returns None if the file is absent (extract_chrom_features then uses the metadata fallback)."""
    import glob as _glob

    id_str = dataset_id.replace("report", "").zfill(4)
    matches = []
    for dir_pattern in (id_str, f"{id_str}_*"):
        matches = _glob.glob(os.path.join(repo_rt_root, dir_pattern, f"{id_str}_gradient.tsv"))
        if matches:
            break
    if not matches:
        return None
    df = pd.read_csv(matches[0], sep="\t")
    t_col = next((c for c in df.columns if c.strip().lower().startswith("t ")), None)
    b_col = next((c for c in df.columns if c.strip().lower().startswith("b ")), None)
    if t_col is None or b_col is None or len(df) == 0:
        return None
    prof = df[[t_col, b_col]].apply(pd.to_numeric, errors="coerce").dropna().to_numpy(np.float32)
    prof = prof[np.argsort(prof[:, 0])]                                  # ensure increasing time
    return prof if len(prof) else None


def get_chrom_features(dataset_id: str, repo_rt_root: str) -> Tuple[np.ndarray, np.ndarray]:
    """Full chromatography feature vector for a dataset: loads metadata + gradient profile and
    extracts. Returns zeros if the metadata is missing."""
    row = load_dataset_metadata(dataset_id, repo_rt_root)
    if row is None:
        print(f"[chrom_encoder] WARNING: metadata not found for {dataset_id}, using zeros.")
        return (np.zeros(TOTAL_FLOAT_DIM, dtype=np.float32), np.zeros(TOTAL_INT_DIM, dtype=np.float32))
    return extract_chrom_features(row, load_gradient_profile(dataset_id, repo_rt_root))


def build_chrom_feature_map(
    dataset_ids: List[str],
    repo_rt_root: str,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    Build a mapping {dataset_id: (float_feats, int_feats)} for each dataset (real RepoRT metadata +
    gradient profile). Missing datasets fall back to zeros with a warning.
    """
    return {did: get_chrom_features(did, repo_rt_root) for did in dataset_ids}
