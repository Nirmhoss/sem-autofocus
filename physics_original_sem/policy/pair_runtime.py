"""NumPy STOP heads for the frozen Hybrid20 controller. Positions are relative to the first photo."""

import json

import numpy as np

from ..paths import WEIGHTS
from .displacement import Frozen, Predictor
from .primitives import DIR, add, canonical, features, local_input, local_key, vector


class Pair:
    def __init__(self, split="vol0", mode="stops"):
        self.mode = mode.lower()
        if self.mode not in ("stops", "balanced"):
            raise ValueError(mode)
        root = WEIGHTS / split / "policy"
        self.jump = Frozen(root / "posterior.npz")
        meta = json.loads((root / "policy.json").read_text(encoding="utf-8-sig"))
        self.cut = meta["cut"]
        self.curve = meta["curve"]
        self.trees = {}
        for k in ("local", "neighbor", "original", "necessity", "flat", "steep"):
            with np.load(root / (k + ".npz"), allow_pickle=False) as z:
                self.trees[k] = Predictor(z, k)

    def displacement(self, center, z_plus, z_minus):
        return self.jump.infer(center, z_plus, z_minus)[0][0]

    def estimates(self, p, seq):
        key = local_key(p, seq)
        x = canonical(local_input(key, self.s)[None], [key[1]])
        return (
            key[1],
            self.trees["local"].predict(x)[0, 0],
            None,
            self.trees["neighbor"].predict(x)[0],
        )

    def scores(self, x, z, m):
        out = np.zeros((len(m), 3))
        for k, q, j in [
            ("flat", x[:, 179] <= self.cut, 0),
            ("steep", x[:, 179] > self.cut, 0),
            ("original", m[:, 5] > 0, 1),
            ("necessity", m[:, 7] > 0, 2),
        ]:
            if q.any():
                out[q, j] = self.trees[k].predict((z if j == 0 else x)[q])[:, 0]
        out[:, 2] = np.interp(out[:, 2], *self.curve)
        return out

    def action(self, positions, rows, terminal=None):
        """Return None, ('stop', leader), or ('probe', target, leader) before the proposed action."""
        seq = list(map(tuple, positions))
        if len(seq) != len(rows) or len(seq) != len(set(seq)):
            raise ValueError("Expected unique paid frames")
        self.b = dict(zip(seq, rows))
        self.s = {p: vector(row) for p, row in self.b.items()}
        state = features(seq, None if terminal is None else tuple(terminal), self)
        if state is None:
            return
        x, z, meta = state
        m = np.asarray([0, *meta])
        p = seq[m[3]]
        local, hist, need = self.scores(x[None], z[None], m[None])[0]
        if m[5] and (m[6] or local >= 0.85 or hist >= 0.985):
            return "stop", p
        if self.mode == "balanced" and m[2] and m[7] and need >= 0.15:
            return "probe", add(p, DIR[m[4]]), p

    def finish_probe(self, target, leader, row):
        return target if vector(row)[0] > self.s[leader][0] else leader
