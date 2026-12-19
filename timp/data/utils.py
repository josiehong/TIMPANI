"""
Shared data utilities for all baseline methods.
No imports from scripts/ or timp/.
"""
import functools
import glob
import os
import numpy as np
from sklearn.model_selection import KFold
from rdkit import Chem


def load_smiles_and_rt(npz_path):
    """
    Load SMILES strings and RT values from the source data files.

    The preprocessed graph NPZ files store only graph tensors (no SMILES).
    This function derives the dataset name from npz_path and reads from the
    original source files:
      - SMRT  : <data_root>/SMRT_dataset.sdf  (RT from RETENTION_TIME property)
      - report*: <data_root>/RepoRT/processed_data/<ID>_*/<ID>_rtdata_isomeric_success.tsv

    Parameters
    ----------
    npz_path : str
        Path to the preprocessed graph NPZ, e.g.
        "data/processed_graph/dataset_graph_SMRT.npz"

    Returns
    -------
    smiles_list : list[str]
    rt_array    : np.ndarray, shape (N,)
    """
    # Derive dataset name and data_root from path
    basename = os.path.basename(npz_path)           # dataset_graph_SMRT.npz
    name = basename.replace("dataset_graph_", "").replace(".npz", "")  # SMRT or report0184
    # data_root is two levels up from processed_graph/
    data_root = os.path.dirname(os.path.dirname(os.path.abspath(npz_path)))

    if name == "SMRT":
        sdf_path = os.path.join(data_root, "SMRT_dataset.sdf")
        if not os.path.exists(sdf_path):
            raise FileNotFoundError(f"SMRT SDF not found: {sdf_path}")
        suppl = Chem.SDMolSupplier(sdf_path, removeHs=False)
        smiles_list, rt_list = [], []
        for mol in suppl:
            if mol is None:
                continue
            try:
                Chem.SanitizeMol(mol)
                rt = mol.GetDoubleProp("RETENTION_TIME")
                smi = Chem.MolToSmiles(mol)
                smiles_list.append(smi)
                rt_list.append(rt)
            except Exception:
                continue
        return smiles_list, np.array(rt_list, dtype=np.float32)

    else:
        # RepoRT dataset — directory is named by numeric ID only (e.g. "0027/"),
        # not the full "report0027" name used in the NPZ filename.
        report_root = os.path.join(data_root, "RepoRT", "processed_data")
        numeric_id = name.replace("report", "")   # "report0027" → "0027"
        # Try exact dir first, then wildcard suffix
        for pat in [
            os.path.join(report_root, numeric_id, f"{numeric_id}_rtdata_isomeric_success.tsv"),
            os.path.join(report_root, f"{numeric_id}_*", f"{numeric_id}_rtdata_isomeric_success.tsv"),
            os.path.join(report_root, f"{name}_*", f"{name}_rtdata_isomeric_success.tsv"),
        ]:
            matches = glob.glob(pat)
            if matches:
                break
        if not matches:
            raise FileNotFoundError(
                f"RepoRT TSV not found for {name}. "
                f"Tried numeric_id={numeric_id!r} under {report_root}"
            )
        tsv_path = matches[0]
        import pandas as pd
        df = pd.read_csv(tsv_path, sep="\t")
        smiles_col = "smiles.std" if "smiles.std" in df.columns else "smiles"
        rt_col = "rt" if "rt" in df.columns else "RT"
        df = df[[smiles_col, rt_col]].dropna()
        df.columns = ["smiles", "rt"]
        df["rt"] = pd.to_numeric(df["rt"], errors="coerce")
        df = df.dropna(subset=["rt"])
        return df["smiles"].tolist(), df["rt"].values.astype(np.float32)


@functools.lru_cache(maxsize=None)
def flat_smiles(smi):
    """Canonical 2D SMILES: atom maps stripped, stereo dropped, or None if invalid.

    This is the compound identity used for leakage checks: stereoisomers count as
    the same compound (same rule as ``scripts/compute_pool_exclusion.py``).
    """
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None:
        return None
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)


def canonicalize_smiles(smi):
    """Return canonical SMILES, or None if invalid."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def canonicalize_and_dedup(smiles_list, rt_array):
    """
    Canonicalize all SMILES and deduplicate by canonical SMILES, AVERAGING the retention times
    of duplicates (uses every replicate measurement and is order-independent, unlike keep-first).

    Compounds are returned in first-seen order, so the deduplicated set and its ordering match
    keep-first exactly --- only the RT label of a duplicated compound changes (mean, not first).

    Returns
    -------
    canon_smiles : list[str]   — deduplicated canonical SMILES (first-seen order)
    rt_array     : np.ndarray  — mean RT per unique compound
    orig_indices : np.ndarray  — first original index of each unique compound
    """
    order = []
    rts = {}
    first_idx = {}

    for i, smi in enumerate(smiles_list):
        csmi = canonicalize_smiles(str(smi))
        if csmi is None:
            continue
        if csmi not in rts:
            rts[csmi] = []
            first_idx[csmi] = i
            order.append(csmi)
        rts[csmi].append(rt_array[i])

    rt_list = [float(np.mean(rts[c])) for c in order]
    orig_idx_list = [first_idx[c] for c in order]
    return order, np.array(rt_list, dtype=np.float32), np.array(orig_idx_list)


def determine_thr(rt):
    """Non-eluting (void) RT threshold. Mirrors ``scripts/preprocess_graph.determine_thr``:
    walk the unique RTs ascending, tracking the last **repeated** RT (the void plateau, where many
    compounds co-elute); stop once 3 consecutive **unique** RTs appear (the real separation region).
    Compounds with ``rt <= thr`` are non-eluting and should be dropped. Returns the threshold (0.0
    when no early co-elution plateau exists, i.e. a strict no-op for well-separated datasets)."""
    rt = np.asarray(rt, dtype=np.float64)
    vals, counts = np.unique(rt, return_counts=True)   # sorted ascending, like value_counts().sort_index()
    thr, pre_single, c = 0.0, True, 0
    for v, cnt in zip(vals, counts):
        if cnt > 1:
            thr, pre_single, c = float(v), False, 0
        elif cnt == 1 and pre_single:
            c += 1
        else:
            pre_single, c = True, 1
        if c > 2:
            return thr
    return thr


def kfold_split(n_or_smiles, cv_id, n_splits=5, seed=42):
    """
    Compound-level k-fold split.

    Parameters
    ----------
    n_or_smiles : int or list[str]
        If int, split indices 0..n-1.
        If list, used only for its length (canonical SMILES already deduped by caller).
    cv_id       : int  — which fold to use as test (0-indexed)
    n_splits    : int
    seed        : int

    Returns
    -------
    train_idx : np.ndarray
    test_idx  : np.ndarray
    """
    # Env override so all baselines can be run at a chosen fold seed without
    # editing each run.py, e.g. FOLD_SEED=42 to pair with the TSTL runs.
    seed = int(os.environ.get("FOLD_SEED", seed))
    n = n_or_smiles if isinstance(n_or_smiles, int) else len(n_or_smiles)
    if n_splits == 1:
        # Sanity-check mode: 80/20 split, no CV
        rng = np.random.RandomState(seed)
        perm = rng.permutation(n)
        split = int(0.8 * n)
        return perm[:split], perm[split:]
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(kf.split(range(n)))
    train_idx, test_idx = splits[cv_id]
    return train_idx, test_idx


def scaffold_kfold_split(smiles, cv_id, n_splits=5, seed=42):
    """
    Scaffold-grouped k-fold split (Bemis-Murcko, chirality ignored).

    All compounds sharing a scaffold land in the same fold, so test scaffolds are
    unseen in training. Scaffold groups larger than n / (2 * n_splits) are placed
    first, largest first, each into the currently smallest fold; the remaining
    groups are shuffled with ``seed`` and placed the same way. Acyclic molecules
    share the empty scaffold. Same interface and FOLD_SEED override as
    ``kfold_split``.
    """
    from rdkit.Chem.Scaffolds import MurckoScaffold

    seed = int(os.environ.get("FOLD_SEED", seed))
    groups = {}
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(str(smi))
        scaffold = ""
        if mol is not None:
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(
                mol=mol, includeChirality=False)
        groups.setdefault(scaffold, []).append(i)

    if len(groups) < n_splits:
        raise ValueError(f"scaffold split needs at least {n_splits} scaffold groups for "
                         f"{n_splits} folds, got {len(groups)}")
    n = len(smiles)
    big = [g for g in groups.values() if len(g) > n / (2 * n_splits)]
    small = [g for g in groups.values() if len(g) <= n / (2 * n_splits)]
    big.sort(key=len, reverse=True)
    np.random.RandomState(seed).shuffle(small)

    folds = [[] for _ in range(n_splits)]
    for group in big + small:
        folds[int(np.argmin([len(f) for f in folds]))].extend(group)
    test_idx = np.array(sorted(folds[cv_id]), dtype=int)
    train_idx = np.setdiff1d(np.arange(n), test_idx)
    return train_idx, test_idx


def cv_split(smiles, cv_id, n_splits=5, seed=42, scheme="random"):
    """Target CV split: random k-fold (``scheme="random"``) or scaffold k-fold."""
    if scheme == "scaffold":
        return scaffold_kfold_split(smiles, cv_id, n_splits=n_splits, seed=seed)
    if scheme != "random":
        raise ValueError(f"unknown split scheme: {scheme}")
    return kfold_split(smiles, cv_id, n_splits=n_splits, seed=seed)


def drop_molecules(tasks, smiles_to_drop, min_mols, key=None):
    """
    Remove molecules from upstream tasks, e.g. a target's test-fold compounds.

    Each task is a dict with parallel ``smiles``, ``graphs`` and ``labels``
    entries (labels: an indexable tensor or array). Tasks left with fewer than
    ``min_mols`` molecules are dropped. Labels keep the task's normalization.
    With ``key`` (e.g. ``flat_smiles``), a molecule is removed when ``key(smiles)``
    is in ``smiles_to_drop``, so ``smiles_to_drop`` must hold keys too.

    Returns:
        (kept_tasks, n_removed): the filtered tasks and the number of
        molecules removed across all tasks.
    """
    kept, n_removed = [], 0
    for task in tasks:
        keep = [i for i, smi in enumerate(task["smiles"])
                if (key(smi) if key else smi) not in smiles_to_drop]
        n_removed += len(task["smiles"]) - len(keep)
        if len(keep) < min_mols:
            continue
        if len(keep) == len(task["smiles"]):
            kept.append(task)
            continue
        kept.append({
            **task,
            "smiles": [task["smiles"][i] for i in keep],
            "graphs": [task["graphs"][i] for i in keep],
            "labels": task["labels"][keep],
        })
    return kept, n_removed


def random_val_split(train_idx, val_ratio=0.1, seed=42):
    """
    Split train_idx into train_subset and val_subset.

    Returns
    -------
    train_sub_idx : np.ndarray
    val_sub_idx   : np.ndarray
    """
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(train_idx))
    val_size = max(1, int(val_ratio * len(train_idx)))
    val_sub = train_idx[idx[:val_size]]
    train_sub = train_idx[idx[val_size:]]
    return train_sub, val_sub


def normalize_rt(train_labels):
    """
    Returns (mean, std) computed from train_labels.
    """
    mean = float(np.mean(train_labels))
    std = float(np.std(train_labels))
    if std < 1e-8:
        std = 1.0
    return mean, std


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="report0184")
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--data_root", default="data/processed_graph")
    args = parser.parse_args()

    npz = os.path.join(args.data_root, f"dataset_graph_{args.dataset}.npz")
    smiles, rt = load_smiles_and_rt(npz)
    print(f"Loaded {len(smiles)} molecules from {args.dataset}")
    canon, rt_dedup, orig_idx = canonicalize_and_dedup(smiles, rt)
    print(f"After canonicalize+dedup: {len(canon)} unique compounds")
    train_idx, test_idx = kfold_split(len(canon), cv_id=0, n_splits=args.n_folds)
    print(f"Fold 0: train={len(train_idx)}, test={len(test_idx)}")
    train_sub, val_sub = random_val_split(train_idx)
    print(f"  train_sub={len(train_sub)}, val_sub={len(val_sub)}")
    mean, std = normalize_rt(rt_dedup[train_idx])
    print(f"  RT mean={mean:.2f}, std={std:.2f}")
