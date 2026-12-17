import io

import numpy as np
import pytest

from molbatch.featurize import DESCRIPTOR_NAMES, FP_BITS, featurize, featurize_smiles
from molbatch.score import new_weights, score

CSV = b"chembl_id,smiles\nA,CCO\nB,c1ccccc1\nC,not-a-smiles\nD,CC(=O)Oc1ccccc1C(=O)O\n"


def desc(smiles, name):
    return float(featurize_smiles(smiles)[0][DESCRIPTOR_NAMES.index(name)])


def test_known_descriptors():
    assert desc("CCO", "MolWt") == pytest.approx(46.069, abs=0.01)            # ethanol
    assert desc("CCO", "NumHDonors") == 1
    assert desc("c1ccccc1", "NumAromaticRings") == 1                          # benzene
    assert desc("c1ccccc1", "MolWt") == pytest.approx(78.11, abs=0.01)
    assert desc("CC(=O)Oc1ccccc1C(=O)O", "HeavyAtomCount") == 13              # aspirin
    assert desc("CC(=O)Oc1ccccc1C(=O)O", "MolWt") == pytest.approx(180.16, abs=0.01)


def test_fingerprint_is_deterministic_and_structure_dependent():
    _, a = featurize_smiles("CCO")
    _, a2 = featurize_smiles("OCC")  # same molecule, different SMILES
    _, b = featurize_smiles("c1ccccc1")
    assert a.shape == (FP_BITS,) and a.sum() > 0
    assert (a == a2).all()
    assert (a != b).any()


def test_invalid_smiles_returns_none():
    assert featurize_smiles("not-a-smiles") is None


def test_featurize_shard_keeps_invalid_rows_flagged():
    data = np.load(io.BytesIO(featurize(CSV)))
    assert list(data["ids"]) == ["A", "B", "C", "D"]
    assert list(data["valid"]) == [True, True, False, True]
    assert data["descriptors"].shape == (4, len(DESCRIPTOR_NAMES))
    assert data["fingerprints"].shape == (4, FP_BITS // 8)
    assert np.isfinite(data["descriptors"]).all()


def test_score_is_deterministic_and_bounded():
    feats, weights = featurize(CSV), new_weights(seed=0)
    out = score(feats, weights)
    assert out == score(feats, new_weights(seed=0))
    rows = [line.split(",") for line in out.decode().splitlines()]
    assert rows[0] == ["chembl_id", "valid", "score"]
    assert [r[0] for r in rows[1:]] == ["A", "B", "C", "D"]
    assert rows[3] == ["C", "0", ""]
    assert all(0.0 < float(r[2]) < 1.0 for r in rows[1:] if r[1] == "1")
