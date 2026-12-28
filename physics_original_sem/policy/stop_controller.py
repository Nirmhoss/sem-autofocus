"""NumPy extension to the frozen COMBINED model."""

import json

import numpy as np

from ..paths import WEIGHTS
from .combined import Combined
from .pair_runtime import Predictor
from .peaks_controller import surfaces, visible_m
from .primitives import consensus, features, fields_a, local_key, winner


def state_s(seq, p, b, s):
    j = len(seq)
    if not 4 <= j <= 18:
        return
    mask = local_key(p, seq)[1]
    if mask.bit_count() < 2 or not consensus(p, seq, s):
        return
    standard = j >= 5 and p != seq[-1] and mask.bit_count() >= 3
    return np.concatenate([fields_a(seq, b), visible_m(seq, p, s)]).astype("f"), int(standard)


def forest_x(x):
    # Include paid history and masked axial drops, plus the 18 leader signals.
    return np.column_stack([x[:, :289], x[:, -18:]]).astype("f")


def gate_x(x, coupled):
    if not coupled:
        return x
    return np.column_stack([x, surfaces(x, True).reshape(len(x), 130)]).astype("f")


def head_score(key, q):
    if key == "center":
        return q[:, 0]
    return np.minimum(q[:, 0], 1.0 - q[:, 1])


def permit(values, cut):
    return (values >= cut["rule"]) if cut else np.zeros(len(values), bool)


def raw_channels(scores):
    parts = [head_score(k, scores[k]) for k in ("center", "counterfactual", "equal", "worst")]
    parts.extend(
        [1.0 - scores["threshold"][:, 0], scores["threshold"][:, 1], scores["threshold"][:, 2]]
    )
    return np.column_stack(parts)


def fusion(q, maps):
    a = np.stack([np.interp(col, *curve) for col, curve in zip(q.T, maps, strict=True)], axis=1)
    return a.mean(1), a.min(1)


class StopController(Combined):
    def __init__(self, split="vol0", rule="pair"):
        super().__init__(split)
        self.rule = rule
        root = WEIGHTS / split / "policy" / "stop_extra"
        self.extra = {}
        self.meta = json.loads((root / "gates.json").read_text(encoding="utf8"))
        for k in ("center", "counterfactual", "cost", "equal", "worst"):
            with np.load(root / (k + ".npz"), allow_pickle=False) as z:
                self.extra[k] = Predictor(z, k)

    def decisions(self, x, legacy):
        core = forest_x(x)
        scores = {k: model.predict(core) for k, model in self.extra.items()}
        scores["threshold"] = np.column_stack(
            [
                self.trees["inner"].predict(x[:, :289])[:, 0],
                self.gates["position"].predict(x[:, 175:])[:, 0],
                self.gates["coupled"].predict(gate_x(x[:, 175:], True))[:, 0],
            ]
        )
        first = legacy & (scores["threshold"][:, 0] <= self.limit + 0.04)
        cost = permit(head_score("counterfactual", scores["counterfactual"]), self.meta["cf"]) & (
            scores["cost"][:, 1] >= 1.0
        )
        _, minimum = fusion(raw_channels(scores), self.meta["maps"])
        allvotes = permit(minimum, self.meta["agree"])
        return dict(
            fixed_shift=first,
            cost1=cost,
            unanimous=allvotes,
            pair=first | cost,
            triple=first | cost | allvotes,
        )

    def action(self, positions, rows, terminal=None):
        answer = super().action(positions, rows, terminal)
        if answer is not None or terminal is not None:
            return answer
        seq = list(map(tuple, positions))
        p = winner(seq, self.s)
        a = state_s(seq, p, self.b, self.s)
        if a is None:
            return
        x, standard = a
        flag = False
        if standard:
            f = features(seq, None, self)[0]
            raw = self.trees["augmented"].predict(f[None])[0, 0]
            flag = np.interp(raw, *self.mix_curve) >= 0.985
        if self.rule == "pair":
            if flag and self.trees["inner"].predict(x[None, :289])[0, 0] <= self.limit + 0.04:
                return "stop", p
            a = forest_x(x[None])
            if (
                permit(
                    head_score("counterfactual", self.extra["counterfactual"].predict(a)),
                    self.meta["cf"],
                )[0]
                and self.extra["cost"].predict(a)[0, 1] >= 1.0
            ):
                return "stop", p
            return
        if self.decisions(x[None], np.array([flag]))[self.rule][0]:
            return "stop", p
