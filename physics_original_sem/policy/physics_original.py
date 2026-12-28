import numpy as np

from ..paths import WEIGHTS
from . import displacement as move3
from .displacement import Predictor
from .saved_pair import PairModel


def phys_input(rows, combined):
    """Map three batches of 66 frame features to 179 physics or 242 combined inputs."""
    # Log angular power approximates the sum of object and transfer spectra.
    # Differencing through focus suppresses any static object component.
    angles = np.arange(8) * np.pi / 8
    harmonics = (
        np.stack(
            [
                np.ones(8),
                np.cos(2 * angles),
                np.sin(2 * angles),
                np.cos(4 * angles),
                np.sin(4 * angles),
            ]
        )
        / 8
    )

    def desc(x):
        def log(a):
            return np.log(np.maximum(a.astype("f8"), 1.0e-12))

        p = log(x[:, 30:62]).reshape(len(x), 4, 8)
        f = p @ harmonics.T
        # Contrast between bands and spin-two gradient tensor.
        q = np.column_stack(
            [
                log(x[:, [0, 2, 3, 5, 6, 62, 63]]),
                x[:, 7:10],
                x[:, 64:66],
                log(x[:, 5]) - log(x[:, 6]),
                log(x[:, 3]) - log(x[:, 2]),
                log(x[:, 10:18]) @ harmonics.T,
            ]
        )
        return np.column_stack([f.reshape(len(x), 20), q])

    c, p, m = map(desc, rows)
    slope = (p - m) / 2
    curvature = 2 * c - p - m
    # Regularized quadratic vertex. Sign of curvature preserved.
    vertex = np.clip(slope * curvature / (curvature**2 + 0.005**2), -5, 5)

    def radial(a):
        return (a[:, 15:20] + a[:, 10:15] - a[:, 5:10] - a[:, :5]) / 2

    spin = slope[:, :20].reshape(len(c), 4, 5)[:, :, 1:3]
    scale = np.sqrt(np.mean(spin**2, axis=(1, 2), keepdims=True) + 1.0e-6)
    x = np.column_stack(
        [
            c,
            slope,
            curvature,
            vertex,
            radial(c),
            radial(slope),
            radial(curvature),
            (spin / scale).reshape(len(c), 8),
        ]
    )
    if combined:
        x = np.column_stack([move3.encode(*rows), x])
    return x.astype("f")


class PhysicsOriginal(PairModel):
    def __init__(self, split="vol0"):
        super().__init__(split)
        with np.load(
            (WEIGHTS / split / "policy" / "physics_original") / "combined.npz", allow_pickle=False
        ) as z:
            self.spectral = Predictor(z, "combined")

    def shifts(self, rows):
        x = phys_input(rows, True)
        # Ten cumulative thresholds define eleven integer offsets per axis (-5 through +5).
        return (self.spectral.predict(x).reshape(-1, 3, 10) < 0.5).sum(axis=2) - 5

    def displacement(self, center, z_plus, z_minus):
        return self.shifts([np.asarray(a)[None] for a in (center, z_plus, z_minus)])[0]
