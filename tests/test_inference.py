"""Additional checks when inference dependencies or the full model are available."""

import os
import unittest
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPS = all(find_spec(x) for x in ["numpy", "scipy", "cv2", "yaml", "gymnasium"])
DATA = Path(os.getenv("SEM_DATA", ROOT / "data/sem_fastgym_v1"))


@unittest.skipUnless(DEPS, "Install requirements.txt for numerical checks")
class InferenceTests(unittest.TestCase):
    def test_symmetric_inputs_have_zero_slope(self):
        import numpy as np

        from physics_original_sem.policy.physics_original import phys_input

        same = np.ones((2, 66), dtype="f4")
        physics = phys_input([same] * 3, False)
        combined = phys_input([same] * 3, True)
        self.assertEqual(combined.shape, (2, 242))
        self.assertEqual(physics.shape, (2, 179))
        self.assertTrue(np.isfinite(combined).all())
        np.testing.assert_array_equal(physics[:, 39:156], 0)
        np.testing.assert_array_equal(physics, combined[:, -179:])

    @unittest.skipUnless(
        (DATA / "volumes.csv").is_file() and (ROOT / "weights/vol0/hybrid.npz").is_file(),
        "Set SEM_DATA and install vol0 weights for live replay",
    )
    def test_raw_image_search(self):
        from run import Controller, expected, play, simulator

        start = [-3, 0, -3]
        row = next(r for r in expected("vol", 32)["runs"] if r["path"][0] == start)
        got = play(Controller("vol0"), simulator(DATA, 32), 32, start)
        self.assertEqual(got, row)
        self.assertEqual(got["paid"], 13)


if __name__ == "__main__":
    unittest.main()
