"""Transform selected and imputed columns using the stored fit state."""
import numpy as np

class Cleaner:
    def transform(self, X):
        values = np.asarray(X, dtype=float)[:, self.indices]
        return np.where(np.isfinite(values), values, self.median)
