"""Additional early decisions over the frozen controller. NumPy only."""

from itertools import product

import numpy as np

from ..paths import WEIGHTS
from .balanced_nested import Controller
from .pair_runtime import Predictor
from .primitives import add, features, sub

DIR = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))
ALLDIR = (*DIR, *(u for u in product((-1, 0, 1), repeat=3) if sum(map(abs, u)) >= 2))
OFF = {u: i for i, u in enumerate(ALLDIR)}
U26 = np.array(ALLDIR, "f8")
BASIS = np.column_stack(
    [U26, U26**2, U26[:, 0] * U26[:, 1], U26[:, 0] * U26[:, 2], U26[:, 1] * U26[:, 2]]
)


def mask_m(seq, p):
    return sum(1 << OFF[t] for t in {sub(u, p) for u in seq} if t in OFF)


def masks_m(codes):
    return (np.asarray(codes, dtype=np.int64)[:, None] & (1 << np.arange(26))) > 0


def encode_m(center, delta, seen):
    visible = delta * seen[:, :, None]
    return np.column_stack(
        [
            seen[:, :6],
            visible[:, :6].reshape(len(seen), 108),
            seen,
            visible[:, :, :4].reshape(len(seen), 104),
            center,
        ]
    ).astype("f")


def visible_m(seq, p, s):
    code = mask_m(seq, p)
    a = masks_m([code])
    diff = np.zeros((1, 26, 18))
    for j in np.flatnonzero(a[0]):
        diff[0, j] = s[p] - s[add(p, ALLDIR[j])]
    return encode_m(np.asarray([s[p]]), diff, a)[0]


def surfaces(x, cross=True):
    size = 9 if cross else 6
    D = BASIS[:, :size]
    mask = x[:, 114:140]
    dy = -x[:, 140:244].reshape(len(x), 26, 4)
    gram = (D.T[None] * mask[:, None, :]) @ D
    ridge = np.diag([0.08] * 3 + [0.14] * 3 + [0.28] * 3)[:size, :size]
    inv = np.linalg.inv(gram + ridge)
    proj = D @ inv
    inc = proj @ (D.T @ (dy * mask[:, :, None]))
    leverage = np.sqrt(np.maximum(0, (proj * D).sum(-1)))
    return np.concatenate([inc, leverage[:, :, None]], axis=-1).astype("f")


class PeakController(Controller):
    def __init__(self, split="vol0", mode="combined"):
        super().__init__(split)
        if mode not in ("combined", "dual", "position", "coupled", "relaxed"):
            raise ValueError(mode)
        self.policy = mode
        self.gates = {}
        for k in ("position", "coupled"):
            with np.load(
                (WEIGHTS / split / "policy" / "peaks") / (k + ".npz"), allow_pickle=False
            ) as z:
                self.gates[k] = Predictor(z, k)

    def accept(self, x, risk):
        if self.policy == "relaxed":
            return risk <= self.limit + 0.02
        if self.policy == "position":
            return self.gates["position"].predict(x)[:, 0] >= 0.92
        full = surfaces(x, True)
        good = (
            self.gates["coupled"].predict(np.column_stack([x, full.reshape(len(x), 130)]))[:, 0]
            >= 0.92
        )
        if self.policy == "coupled":
            return good
        good |= risk <= self.limit + 0.02
        if self.policy == "combined":
            good |= self.gates["position"].predict(x)[:, 0] >= 0.92
        return good

    def action(self, positions, rows, terminal=None):
        answer = super().action(positions, rows, terminal)
        if answer is not None or terminal is not None:
            return answer
        seq = list(map(tuple, positions))
        obs = features(seq, None, self)
        if obs is None:
            return
        x, z, meta = obs
        if not meta[4]:
            return
        mixed = self.trees["augmented"].predict(x[None])[0, 0]
        if np.interp(mixed, *self.mix_curve) < 0.985:
            return
        p = seq[meta[2]]
        risk = self.trees["inner"].predict(np.concatenate([x[:175], z])[None])[:, 0]
        if self.accept(visible_m(seq, p, self.s)[None], risk)[0]:
            return "stop", p
