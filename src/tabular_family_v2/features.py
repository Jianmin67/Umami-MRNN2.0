"""Serialization-compatible transform for the published TabPFN recipe."""
import numpy as np
from umami_mrnn2.inputs import Inputs, compact_positions


class Transform:
    def transform(self, frame, raw=None):
        raw = raw or Inputs()
        blocks = []
        for part in self.parts:
            kind = part["kind"]
            if kind == "D":
                values = part["cleaner"].transform(raw.get(frame,"D"))[:,part["indices"]]
            elif kind == "pc":
                cleaned = part["cleaner"].transform(raw.get(frame,part["source"]))
                values = part["pca"].transform(part["scale"].transform(cleaned))[:,:part["count"]]
            elif kind == "compact":
                values = np.stack([compact_positions(seq) for seq in frame.canonical_sequence])[:,part["indices"]]
            else:
                raise ValueError(f"Unsupported fitted block {kind}")
            blocks.append(values)
        return np.concatenate(blocks,axis=1).astype(np.float32)
