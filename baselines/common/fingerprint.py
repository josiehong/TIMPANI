"""
Shared fingerprint and descriptor utilities for baseline methods.
Provides MACCS keys (RDKit), Mordred 2D descriptors, and ECFP.
No imports from scripts/ or timp/.
"""
import os
import numpy as np
from rdkit import Chem
from rdkit.Chem import MACCSkeys, AllChem


def compute_maccs(smiles):
    """
    Compute 166-bit MACCS keys for a SMILES string.

    Returns np.ndarray shape (166,) with float32 values {0, 1}.
    Returns None if SMILES is invalid.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = MACCSkeys.GenMACCSKeys(mol)
    return np.array(fp, dtype=np.float32)


def compute_ecfp(smiles, radius=2, n_bits=1024):
    """
    Compute ECFP fingerprint (Morgan circular fingerprint).

    Parameters
    ----------
    radius : int   — ECFP radius (2 = ECFP4)
    n_bits : int   — bit vector length

    Returns np.ndarray shape (n_bits,) with float32 values {0, 1}, or None.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
    return np.array(fp, dtype=np.float32)


def compute_mordred(smiles, ignore_3d=True):
    """
    Compute Mordred 2D descriptors for a SMILES string.

    Requires: pip install mordred

    Returns np.ndarray shape (n_descriptors,) as float32 (NaN for failed descriptors).
    Returns None if SMILES is invalid.
    """
    try:
        from mordred import Calculator, descriptors as mordred_descs
    except ImportError:
        raise ImportError("Please install mordred: pip install mordred")

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    calc = Calculator(mordred_descs, ignore_3D=ignore_3d)
    result = calc(mol)
    values = []
    for v in result:
        try:
            values.append(float(v))
        except Exception:
            values.append(np.nan)
    return np.array(values, dtype=np.float32)


def get_mordred_descriptor_names(ignore_3d=True):
    """Return the list of Mordred descriptor names (same order as compute_mordred)."""
    try:
        from mordred import Calculator, descriptors as mordred_descs
    except ImportError:
        raise ImportError("Please install mordred: pip install mordred")
    calc = Calculator(mordred_descs, ignore_3D=ignore_3d)
    return [str(d) for d in calc.descriptors]


def clean_mordred_matrix(X, missing_thresh=0.4, zero_thresh=0.6):
    """
    Clean a Mordred descriptor matrix (N × D).

    Steps:
    1. Replace inf → NaN
    2. Drop columns with ≥ missing_thresh fraction of NaN values
    3. Drop columns with > zero_thresh fraction of zero (or NaN-filled-as-0) values
    4. Fill remaining NaN values using the mean of the 5 most MACCS-similar compounds

    Parameters
    ----------
    X : np.ndarray shape (N, D), float32 — raw Mordred descriptors

    Returns
    -------
    X_clean     : np.ndarray shape (N, D_clean)
    kept_cols   : np.ndarray of int — indices of kept columns in original D
    """
    X = X.copy().astype(np.float64)
    X[~np.isfinite(X)] = np.nan

    n, d = X.shape
    # Step 2: drop high-missing columns
    missing_frac = np.mean(np.isnan(X), axis=0)
    keep1 = missing_frac < missing_thresh

    # Step 3: drop high-zero columns (treat NaN as 0 for this check)
    X_nz = np.where(np.isnan(X), 0.0, X)
    zero_frac = np.mean(X_nz == 0.0, axis=0)
    keep2 = zero_frac <= zero_thresh

    kept_cols = np.where(keep1 & keep2)[0]
    X_clean = X[:, kept_cols]

    # Step 4: impute remaining NaN by column median (simpler than 5-NN for robustness)
    # Wang 2023 uses 5-NN by fingerprint similarity; use median as default
    # (caller can optionally supply MACCS matrix for 5-NN imputation)
    col_median = np.nanmedian(X_clean, axis=0)
    for j in range(X_clean.shape[1]):
        nan_mask = np.isnan(X_clean[:, j])
        if nan_mask.any():
            X_clean[nan_mask, j] = col_median[j]

    return X_clean.astype(np.float32), kept_cols


def clean_mordred_matrix_5nn(X_mordred, X_maccs, missing_thresh=0.4, zero_thresh=0.6,
                              n_max_for_5nn=10000):
    """
    Clean Mordred matrix using 5-NN imputation based on MACCS similarity
    (Wang 2023 specific variant).

    Parameters
    ----------
    X_mordred    : (N, D) raw Mordred descriptors
    X_maccs      : (N, 166) MACCS fingerprints (used for similarity)
    n_max_for_5nn: if N exceeds this, fall back to column-median imputation.
                   The full N×N pairwise distance matrix is infeasible for large N
                   (e.g. SMRT with ~80k compounds requires ~51 GB). Default: 10000.

    Returns
    -------
    X_clean   : (N, D_clean) cleaned Mordred descriptors
    kept_cols : ndarray of int
    """
    X = X_mordred.copy().astype(np.float64)
    X[~np.isfinite(X)] = np.nan

    missing_frac = np.mean(np.isnan(X), axis=0)
    keep1 = missing_frac < missing_thresh
    X_nz = np.where(np.isnan(X), 0.0, X)
    zero_frac = np.mean(X_nz == 0.0, axis=0)
    keep2 = zero_frac <= zero_thresh
    kept_cols = np.where(keep1 & keep2)[0]
    X_clean = X[:, kept_cols]

    n = X_clean.shape[0]

    if n > n_max_for_5nn:
        # Fall back to column-median imputation: O(N·D) instead of O(N²)
        print(f"    [5-NN] N={n} > {n_max_for_5nn}; using column-median imputation.", flush=True)
        col_median = np.nanmedian(X_clean, axis=0)
        for j in range(X_clean.shape[1]):
            nan_mask = np.isnan(X_clean[:, j])
            if nan_mask.any():
                X_clean[nan_mask, j] = col_median[j]
    else:
        from sklearn.metrics import pairwise_distances
        maccs = X_maccs.astype(np.float64)
        dist = pairwise_distances(maccs, metric="jaccard")

        for i in range(n):
            nan_mask = np.isnan(X_clean[i])
            if not nan_mask.any():
                continue
            d_row = dist[i].copy()
            d_row[i] = np.inf
            nn_idx = np.argsort(d_row)[:5]
            for j in np.where(nan_mask)[0]:
                nn_vals = X_clean[nn_idx, j]
                valid = nn_vals[~np.isnan(nn_vals)]
                if len(valid) > 0:
                    X_clean[i, j] = float(np.mean(valid))
                else:
                    col_vals = X_clean[:, j]
                    X_clean[i, j] = float(np.nanmedian(col_vals))

    return X_clean.astype(np.float32), kept_cols


def compute_mordred_batch(smiles_list, n_workers=1, ignore_3d=True):
    """
    Compute Mordred descriptors for a list of SMILES using Mordred's built-in
    multiprocessing (calc.map with nproc=n_workers).

    Significantly faster than calling compute_mordred() in a Python loop because
    the Calculator is created once and molecules are processed in parallel.

    Parameters
    ----------
    smiles_list : list[str]
    n_workers   : int  — number of parallel workers (default 1; use os.cpu_count() for max)
    ignore_3d   : bool

    Returns
    -------
    X    : np.ndarray shape (N, D) float32  — NaN for failed descriptors
    mask : np.ndarray bool (N,)             — False where SMILES was invalid
    """
    try:
        from mordred import Calculator, descriptors as mordred_descs
    except ImportError:
        raise ImportError("Please install mordred: pip install mordred")

    calc = Calculator(mordred_descs, ignore_3D=ignore_3d)

    mols = []
    valid_idx = []
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            mols.append(mol)
            valid_idx.append(i)

    n_desc = len(calc.descriptors)
    X = np.full((len(smiles_list), n_desc), np.nan, dtype=np.float32)
    mask = np.zeros(len(smiles_list), dtype=bool)

    if not mols:
        return X, mask

    # calc.map returns an iterator of Result objects; nproc controls parallelism
    try:
        from tqdm import tqdm
        _wrap = lambda it: tqdm(it, total=len(mols), desc="Mordred", unit="mol")
    except ImportError:
        _wrap = lambda it: it

    rows = []
    for result in _wrap(calc.map(mols, nproc=n_workers, quiet=True)):
        row = []
        for v in result:
            try:
                row.append(float(v))
            except Exception:
                row.append(np.nan)
        rows.append(row)

    for i, (src_idx, row) in enumerate(zip(valid_idx, rows)):
        X[src_idx] = row
        mask[src_idx] = True

    return X, mask


def compute_features_batch(smiles_list, feature_type="maccs", **kwargs):
    """
    Compute features for a list of SMILES strings.

    Parameters
    ----------
    feature_type : str — 'maccs', 'ecfp', 'mordred'
    **kwargs     : passed to the individual compute_* function

    Returns
    -------
    X    : np.ndarray shape (N, D) — NaN rows where computation failed
    mask : np.ndarray bool (N,) — True where computation succeeded
    """
    if feature_type == "maccs":
        fn = compute_maccs
    elif feature_type == "ecfp":
        fn = lambda s: compute_ecfp(s, **kwargs)
    elif feature_type == "mordred":
        fn = lambda s: compute_mordred(s, **kwargs)
    else:
        raise ValueError(f"Unknown feature_type: {feature_type}")

    results = []
    mask = []
    for smi in smiles_list:
        v = fn(smi)
        results.append(v)
        mask.append(v is not None)

    # determine output dim from first valid result
    dim = None
    for v in results:
        if v is not None:
            dim = len(v)
            break
    if dim is None:
        raise ValueError("All SMILES failed feature computation")

    X = np.full((len(smiles_list), dim), np.nan, dtype=np.float32)
    for i, (v, ok) in enumerate(zip(results, mask)):
        if ok:
            X[i] = v

    return X, np.array(mask, dtype=bool)


if __name__ == "__main__":
    test_smiles = ["CC(C)Cc1ccccc1", "c1ccccc1", "O=C(O)c1ccccc1", "invalid_smiles"]
    print("=== MACCS ===")
    X, mask = compute_features_batch(test_smiles, "maccs")
    print(f"shape={X.shape}, valid={mask.sum()}/{len(mask)}")

    print("=== ECFP4 ===")
    X, mask = compute_features_batch(test_smiles, "ecfp", radius=2, n_bits=1024)
    print(f"shape={X.shape}, valid={mask.sum()}/{len(mask)}")

    print("=== Mordred ===")
    try:
        X, mask = compute_features_batch(test_smiles[:3], "mordred")
        print(f"shape={X.shape}, valid={mask.sum()}/{len(mask)}")
        X_clean, kept = clean_mordred_matrix(X)
        print(f"cleaned: shape={X_clean.shape}, kept={len(kept)} cols")
    except ImportError as e:
        print(f"Skipped: {e}")
