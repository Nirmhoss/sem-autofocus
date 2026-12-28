"""Frozen Physics + Original controller, SEM-FASTGym V1.0, budget 20."""

import json

import numpy as np

from . import hybrid as h
from .features import FeatureConfig, FeatureExtractor
from .paths import WEIGHTS
from .policy.physics_original import PhysicsOriginal

SPLITS = ("vol0", "cv0", "cv1", "cv2", "cv3", "cv4")
ZERO = (0, 0, 0)
TRIPLE = (ZERO, (1, 0, 0), (-1, 0, 0))


def _read_controller(split):
    """Restore the exported object graph using only local layer types and numeric arrays."""
    path = WEIGHTS / split
    with np.load(path / "hybrid.npz", allow_pickle=False) as arrays:

        def restore(obj):
            if isinstance(obj, list):
                return list(map(restore, obj))
            if not isinstance(obj, dict):
                return obj
            if "array" in obj:
                return arrays[obj["array"]]
            if "map" in obj:
                return {restore(k): restore(v) for k, v in obj["map"]}
            if "tuple" in obj:
                return tuple(map(restore, obj["tuple"]))
            if "extractor" in obj:
                cfg = obj["extractor"]
                for k in ("groups", "bands"):
                    cfg[k] = tuple(cfg[k])
                return FeatureExtractor(FeatureConfig(**cfg))
            cls = getattr(h, obj["instance"])
            if not isinstance(cls, type) or cls.__module__ != h.__name__:
                raise ValueError("Unknown layer")
            value = object.__new__(cls)
            vars(value).update(restore(obj["fields"]))
            return value

        return restore(json.loads((path / "layers.json").read_text(encoding="utf8")))


class _Finished(Exception):
    pass


class Controller:
    """One instance per worker. Call on an already reset SEMSimulator."""

    def __init__(self, split="vol0"):
        if split not in SPLITS:
            raise ValueError(split)
        if not (WEIGHTS / split / "hybrid.npz").is_file():
            raise FileNotFoundError(
                f"Missing {split} weights. See docs/reproduce.md for installation."
            )
        self.split = split
        self.model = PhysicsOriginal(split)
        self.hybrid = _read_controller(split)

    def __call__(self, sim):
        return self.run(sim)

    def run(self, sim):
        if sim.done or sim.steps != 1 or sim.max_steps != 20:
            raise ValueError("Reset the simulator with max_steps=20 first")
        ctrl = self.hybrid
        model = self.model
        ctrl.cache.clear()
        ctrl.ext.cache.clear()

        class Stream(h.Capture):
            """Let the STOP policy review the proposed move before another exposure."""

            returned = False

            def decide(self, terminal):
                # Reserve room for one verification image and a paid return.
                if self.returned or not 4 <= len(self.frames) <= 18:
                    return
                ans = model.action(list(self.frames), list(self.frames.values()), terminal)
                if not ans:
                    return
                try:
                    if ans[0] == "probe":
                        _, target, p = ans
                        super().measure(target, "check")
                        p = model.finish_probe(target, p, self.frames[target])
                    else:
                        p = ans[1]
                    if p != self.path[-1]:
                        super().measure(p, "return")
                    super().stop()
                except h.EpisodeDone:
                    pass
                raise _Finished

            def measure(self, pos, kind):
                self.decide(pos if kind == "return" else None)
                self.returned = kind == "return"
                return super().measure(pos, kind)

            def stop(self):
                if self.path:
                    self.decide(self.path[-1])
                return super().stop()

        io = Stream(sim, ctrl.ext, ctrl.trees).attach(ctrl.reg)
        io.images = {}
        navigator = h.prepare(io, ctrl, 0, ["hybrid20"], lambda u: ctrl.classify(io.images[u])[1])

        def script():
            # The start is already paid. All coordinates below are relative to that image.
            try:
                for i, u in enumerate(TRIPLE):
                    navigator.visit(u, "start" if not i else "probe")
                # Initialize the navigator, then replace its first jump with the triplet estimate.
                navigator.estimate(ZERO)
                navigator.step = tuple(
                    map(int, model.displacement(*(io.frames[u] for u in TRIPLE)))
                )
                if navigator.step != ZERO:
                    navigator.visit(navigator.step, "correction")
                yield from navigator.navigate_after_jump()
                yield from navigator.refine_moves()
            except h.BudgetStop:
                pass
            # A previous image can win, but the simulated microscope must move back.
            navigator.back(navigator.best)
            io.stop()

        navigator.script = script
        try:
            h.drive(ctrl, [navigator], {})
        except _Finished:
            pass
        self.path = [tuple(map(int, p)) for p in io.path]
        if not sim.done:
            raise RuntimeError("No terminal decision")
        return sim.result
