"""Stage A (CPU pool): SMILES -> RDKit descriptors + Morgan fingerprints."""
import csv
import io

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator

FP_BITS = 2048
DESCRIPTOR_NAMES = [name for name, _ in Descriptors._descList]
_fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_BITS)
RDLogger.DisableLog("rdApp.*")  # invalid SMILES are recorded in `valid`, not logged


def featurize_smiles(smiles):
    """Return (descriptors float32[D], fingerprint uint8[FP_BITS]) or None if unparsable."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    desc = np.array([fn(mol) for _, fn in Descriptors._descList], dtype=np.float64)
    desc = np.nan_to_num(desc, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return desc, _fpgen.GetFingerprintAsNumPy(mol).astype(np.uint8)


def featurize(csv_bytes):
    """CSV (chembl_id,smiles) -> .npz bytes. Unparsable rows are kept with valid=False."""
    rows = list(csv.DictReader(io.StringIO(csv_bytes.decode())))
    desc = np.zeros((len(rows), len(DESCRIPTOR_NAMES)), dtype=np.float32)
    fps = np.zeros((len(rows), FP_BITS), dtype=np.uint8)
    valid = np.zeros(len(rows), dtype=bool)
    for i, row in enumerate(rows):
        feats = featurize_smiles(row["smiles"])
        if feats is not None:
            desc[i], fps[i] = feats
            valid[i] = True
    buf = io.BytesIO()
    np.savez_compressed(buf, ids=np.array([r["chembl_id"] for r in rows]),
                        valid=valid, descriptors=desc,
                        fingerprints=np.packbits(fps, axis=1),
                        descriptor_names=np.array(DESCRIPTOR_NAMES))
    return buf.getvalue()
