import numpy as np

IDS = [0, *range(30, 38), 64, 65]
RAW = ["U01", *[f"b0_a{i}" for i in range(8)], "cos2", "sin2"]
ANG = np.arange(8) * np.pi / 4 + np.pi / 8
BASIS = np.stack((np.ones(8), np.cos(ANG), np.sin(ANG), np.cos(2 * ANG), np.sin(2 * ANG))) / 8
NAMES = [f"{kind}_{k}" for kind in ("center", "slope", "curvature") for k in RAW]
NAMES += [
    f"{t}_{k}"
    for t in ("center", "slope", "curvature", "relative_slope", "scaled_slope")
    for k in ("mean", "cos2", "sin2", "cos4", "sin4")
]
NAMES += [
    "u01_slope_scaled",
    "power_slope_norm",
    "power_curvature_norm",
    "slope_anisotropy",
    "relative_anisotropy",
]


def encode(center, positive, negative):
    def transform(a):
        y = np.asarray(a[..., IDS], dtype="f8").copy()
        y[..., :9] = np.log(np.maximum(y[..., :9], 1.0e-12))
        return y

    c, p, m = map(transform, (center, positive, negative))
    d = (p - m) / 2
    k = 2 * c - p - m
    u = d[..., 1:9]
    w = k[..., 1:9]
    rel = u / (0.03 + np.abs(w))
    scaled = u / (0.03 + np.mean(np.abs(w), axis=-1, keepdims=True))
    hs = [a @ BASIS.T for a in (c[..., 1:9], u, w, rel, scaled)]
    tail = np.stack(
        [
            d[..., 0] / (0.05 + abs(k[..., 0])),
            np.linalg.norm(u, axis=-1),
            np.linalg.norm(w, axis=-1),
            np.linalg.norm(hs[1][..., 1:3], axis=-1),
            np.linalg.norm(hs[3][..., 1:3], axis=-1),
        ],
        axis=-1,
    )
    x = np.concatenate([c, d, k, *hs, tail], axis=-1).astype("f4")
    assert x.shape[-1] == len(NAMES) and np.isfinite(x).all()
    return x


class Predictor:
    def __init__(self, z, prefix):
        for k in ("left", "right", "col", "cut", "values", "roots", "depth"):
            setattr(self, k, z[prefix + k])

    def predict(self, x):
        x = np.atleast_2d(x).astype("f", copy=False)
        r = np.arange(len(x))[:, None]
        j = np.broadcast_to(self.roots, (len(x), len(self.roots)))
        for _ in range(int(self.depth)):
            j = np.where(x[r, self.col[j]] > self.cut[j], self.right[j], self.left[j])
        return self.values[j].mean(1)


class Frozen(Predictor):
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as z:
            super().__init__(z, "posterior")

    def infer(self, center, z_plus, z_minus):
        cdf = self.predict(encode(center, z_plus, z_minus)).reshape(-1, 3, 10)
        return (cdf < 0.5).sum(axis=2) - 5, np.diff(cdf, axis=2, prepend=0.0, append=1.0)
