"""Stage B ("GPU" pool): a small PyTorch MLP scores fingerprints.

Inference runs on CPU. It stands in for a GPU scoring step; the pod requests a
simulated extended resource so that scheduling and quota behave as they would
for real accelerators. The weights are seeded random numbers, not a trained model.
"""
import csv
import io

import numpy as np
import torch

from molbatch.featurize import FP_BITS


def build_model():
    return torch.nn.Sequential(
        torch.nn.Linear(FP_BITS, 256), torch.nn.ReLU(), torch.nn.Linear(256, 1))


def new_weights(seed=0):
    torch.manual_seed(seed)
    buf = io.BytesIO()
    torch.save(build_model().state_dict(), buf)
    return buf.getvalue()


def score(npz_bytes, weights_bytes):
    """Feature .npz bytes -> CSV bytes (chembl_id,valid,score)."""
    data = np.load(io.BytesIO(npz_bytes))
    model = build_model()
    model.load_state_dict(torch.load(io.BytesIO(weights_bytes), weights_only=True))
    model.eval()
    x = torch.from_numpy(np.unpackbits(data["fingerprints"], axis=1).astype(np.float32))
    with torch.no_grad():
        scores = torch.sigmoid(model(x)).squeeze(1).tolist()
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["chembl_id", "valid", "score"])
    for mol_id, ok, s in zip(data["ids"], data["valid"], scores):
        w.writerow([mol_id, int(ok), f"{s:.6f}" if ok else ""])
    return out.getvalue().encode()
