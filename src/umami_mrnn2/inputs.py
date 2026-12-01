"""Label-free inputs for the released peptide classifier."""
from functools import lru_cache
from pathlib import Path
import numpy as np

from .descriptors import sequence_features
from .encoders import public_representation

ROOT = Path(__file__).resolve().parents[2]
CHANNEL = {"D": "descriptors", "E": "esm2_650m", "C": "clm_hybrid_large"}
OPF = ("FYWH","DE","KHR","NQSDECTKRHYW","AGCTIVLKHFYWM","IVL","ASCG","KHRDE","PNDTCAGSV","P")


@lru_cache(maxsize=3)
def reference_block(block):
    with np.load(ROOT / "descriptors" / (CHANNEL[block] + ".npz"), allow_pickle=False) as a:
        return dict(zip(a["sample_ids"], range(len(a["sample_ids"])))), a["values"]


class Inputs:
    def __init__(self, device="cuda"):
        self.device = device
        self.new = {}

    def get(self, frame, block):
        lookup, matrix = reference_block(block)
        ids = frame.sample_id.tolist()
        missing = frame.loc[[key not in lookup and (block,key) not in self.new for key in ids]].drop_duplicates("sample_id")
        if not missing.empty:
            if block == "D":
                vals = [sequence_features(row.canonical_sequence,row.canonical_smiles)[0] for row in missing.itertuples()]
            else:
                vals = public_representation(ROOT, missing, CHANNEL[block], device=self.device)
            self.new.update({(block,key):value for key,value in zip(missing.sample_id,vals)})
        return np.stack([matrix[lookup[key]] if key in lookup else self.new[(block,key)] for key in ids]).astype(np.float64)

def compact_positions(sequence):
    rows = np.zeros((6,7),dtype=np.float32)
    for i, index in enumerate((0,1,2,len(sequence)-1,len(sequence)-2,len(sequence)-3)):
        if 0 <= index < len(sequence):
            rows[i,:6] = [sequence[index] in OPF[k] for k in (0,1,2,3,4,9)]
            rows[i,6] = 1
    return rows.ravel()
