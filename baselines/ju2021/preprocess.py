"""
Compute Mordred descriptors for SMRT and 11 target datasets.
Saves one .npz per dataset in baselines/ju2021/data/.

Usage:
    python baselines/ju2021/preprocess.py --datasets SMRT report0184
    python baselines/ju2021/preprocess.py --all --data_root data
"""
import os
import sys
import argparse
import numpy as np

_BASELINES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _BASELINES_DIR)

from common.data_utils import load_smiles_and_rt, canonicalize_and_dedup
from common.fingerprint import compute_mordred_batch, get_mordred_descriptor_names

TARGET_DATASETS = [
    "report0027", "report0183", "report0184",
    "report0263", "report0264", "report0382",
    "report0383", "report0401", "report0420",
    "report0432", "report0435",
]


def preprocess_dataset(dataset_name, data_root, out_dir, overwrite=False, n_workers=1):
    out_path = os.path.join(out_dir, f"{dataset_name}_mordred.npz")
    if os.path.exists(out_path) and not overwrite:
        print(f"  Skipping {dataset_name} (already exists)")
        return

    npz_path = os.path.join(data_root, "processed_graph", f"dataset_graph_{dataset_name}.npz")
    if not os.path.exists(npz_path):
        print(f"  [warn] Not found: {npz_path}")
        return

    smiles_raw, rt_raw = load_smiles_and_rt(npz_path)
    canon_smiles, rt_array, _ = canonicalize_and_dedup(smiles_raw, rt_raw)
    print(f"  {dataset_name}: {len(canon_smiles)} compounds")

    # Compute Mordred descriptors (parallel via Mordred's built-in nproc)
    print(f"    Computing Mordred descriptors (n_workers={n_workers})...")
    X, mask = compute_mordred_batch(canon_smiles, n_workers=n_workers)
    failed = int((~mask).sum())
    print(f"    Done. Failed: {failed}/{len(canon_smiles)}")

    np.savez_compressed(
        out_path,
        smiles=np.array(canon_smiles, dtype=object),
        rt=rt_array,
        mordred=X,
    )
    print(f"  Saved: {out_path}  shape={X.shape}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=None,
                        help="Dataset names to process (e.g. SMRT report0184)")
    parser.add_argument("--all", action="store_true",
                        help="Process SMRT + all 11 target datasets")
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--out_dir", default="baselines/ju2021/data")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--n_workers", type=int, default=8,
                        help="Parallel workers for Mordred (default: 8)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    datasets = args.datasets or []
    if args.all:
        datasets = ["SMRT"] + TARGET_DATASETS

    if not datasets:
        print("Specify --datasets or --all")
    else:
        for ds in datasets:
            print(f"\nProcessing {ds}...")
            preprocess_dataset(ds, args.data_root, args.out_dir, args.overwrite, args.n_workers)
