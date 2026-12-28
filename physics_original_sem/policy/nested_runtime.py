"""Optional extra STOP gate. Extract next to pair_runtime.py and keep both model folders."""

import json

import numpy as np

from ..paths import WEIGHTS
from .pair_runtime import Pair, Predictor


class NestedPair(Pair):
    def __init__(self, split="vol0", mode="balanced"):
        super().__init__(split, mode)
        root = WEIGHTS / split / "policy" / "nested_cap"
        cfg = json.loads((root / "gate.json").read_text(encoding="utf8"))
        self.limit = cfg["threshold"]
        self.mix_curve = cfg["curve"]
        for k in ("inner", "augmented"):
            with np.load(root / (k + ".npz"), allow_pickle=False) as z:
                self.trees[k] = Predictor(z, k)

    def scores(self, x, z, m):
        out = super().scores(x, z, m)
        eligible = np.flatnonzero(
            (m[:, 5] > 0) & (m[:, 6] == 0) & (out[:, 0] < 0.85) & (out[:, 1] < 0.985)
        )
        if eligible.size:
            raw = self.trees["augmented"].predict(x[eligible])[:, 0]
            candidates = eligible[np.interp(raw, *self.mix_curve) >= 0.985]
            if candidates.size:
                measured = np.column_stack([x[candidates, :175], z[candidates]])
                risk = self.trees["inner"].predict(measured)[:, 0]
                out[candidates[risk <= self.limit], 1] = 1.0
        return out
