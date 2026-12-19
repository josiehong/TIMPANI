"""Tests for the target CV splits and the compound-disjoint pool filter."""
import numpy as np
import pytest

pytest.importorskip("rdkit")
pytest.importorskip("sklearn")
from timp.data.utils import cv_split, drop_molecules, flat_smiles  # noqa: E402

# Three benzene, three cyclohexane and two pyridine derivatives, plus two acyclic.
SMILES = ["c1ccccc1C", "c1ccccc1O", "c1ccccc1N", "C1CCCCC1C", "C1CCCCC1O", "C1CCCCC1N",
          "c1ccncc1C", "c1ccncc1O", "CCO", "CCCN"]
SCAFFOLD = [0, 0, 0, 1, 1, 1, 2, 2, 3, 3]


def test_folds_partition_all_compounds():
    for scheme in ("random", "scaffold"):
        tests = [cv_split(SMILES, k, n_splits=3, scheme=scheme)[1] for k in range(3)]
        assert sorted(np.concatenate(tests)) == list(range(len(SMILES)))
        train, test = cv_split(SMILES, 0, n_splits=3, scheme=scheme)
        assert not set(train) & set(test)


def test_random_split_follows_seed(monkeypatch):
    monkeypatch.delenv("FOLD_SEED", raising=False)
    smiles = [f"C{'C' * i}O" for i in range(40)]
    a = cv_split(smiles, 0, seed=42)[1]
    assert np.array_equal(a, cv_split(smiles, 0, seed=42)[1])
    assert not np.array_equal(a, cv_split(smiles, 0, seed=43)[1])
    monkeypatch.setenv("FOLD_SEED", "43")
    assert np.array_equal(cv_split(smiles, 0, seed=42)[1], cv_split(smiles, 0, seed=43)[1])


def test_scaffold_split_keeps_scaffolds_together():
    for k in range(3):
        test = cv_split(SMILES, k, n_splits=3, scheme="scaffold")[1]
        scaffolds = {SCAFFOLD[i] for i in test}
        assert all(SCAFFOLD[i] not in scaffolds
                   for i in set(range(len(SMILES))) - set(test))


def test_unknown_scheme_raises():
    with pytest.raises(ValueError):
        cv_split(SMILES, 0, scheme="tanimoto")


def test_drop_molecules():
    tasks = [{"smiles": ["A", "B", "C"], "graphs": [1, 2, 3], "labels": np.array([.1, .2, .3])},
             {"smiles": ["A", "D"], "graphs": [4, 5], "labels": np.array([.4, .5])},
             {"smiles": ["E", "F"], "graphs": [6, 7], "labels": np.array([.6, .7])}]
    kept, n_removed = drop_molecules(tasks, {"A"}, min_mols=2)
    assert n_removed == 2
    assert [t["smiles"] for t in kept] == [["B", "C"], ["E", "F"]]
    assert kept[0]["graphs"] == [2, 3] and np.allclose(kept[0]["labels"], [.2, .3])
    assert kept[1] is tasks[2]


def test_drop_molecules_ignores_stereo():
    tasks = [{"smiles": ["CC(N)C(=O)O", "N[C@@H](C)C(=O)O", "CCO", "CCCO"],
              "graphs": [1, 2, 3, 4], "labels": np.array([.1, .2, .3, .4])}]
    test_set = {flat_smiles("C[C@H](N)C(=O)O")}
    kept, n_removed = drop_molecules(tasks, test_set, min_mols=1, key=flat_smiles)
    assert n_removed == 2
    assert kept[0]["smiles"] == ["CCO", "CCCO"]


def test_scaffold_split_needs_enough_scaffolds():
    with pytest.raises(ValueError, match="scaffold groups"):
        cv_split(SMILES, 0, n_splits=5, scheme="scaffold")
