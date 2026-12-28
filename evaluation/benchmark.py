"""Paired comparison in SEMSimulator. No training, no tuning, paid final move."""

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GYM = ROOT / "vendor"
sys.path.insert(0, str(GYM))
from unittest.mock import patch

import cv2
import numpy as np
import onnxruntime as ort
from baselines.methods import METHODS
from scripts import afas_rl_v2 as af
from sem_fastgym import EpisodeDone, SEMSimulator

DATA = Path(os.environ.get("SEM_DATA", ROOT / "data/sem_fastgym_v1")).resolve()
CONFIG = {
    "start": ("stop_at_start", {}),
    "random": ("random_sampling", dict(measure="variance", w=1, k=10)),
    "sweep1": ("coordinate_sweep", dict(w=1, passes=1)),
    "sweep2": ("coordinate_sweep", dict(w=2, passes=1)),
    "hill": ("hill_climb", dict(measure="variance", steps=(1,))),
    "quadratic": ("quadratic_line_search", dict(measure="variance", offsets=(-1, 1))),
    "simplex": ("nelder_mead", dict(init_step=1, xatol=0.5)),
    "onnx": None,
}
TARGET = ROOT / "results" / "references"


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(p, obj):
    tmp = p.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf8", compresslevel=4) as f:
        json.dump(obj, f, allow_nan=False, separators=(",", ":"))
    tmp.replace(p)


def read(p):
    with gzip.open(p, "rt", encoding="utf8") as f:
        return json.load(f)


def init_ppo():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession
    with patch.object(
        ort, "InferenceSession", lambda *a, **kw: session(*a, sess_options=options, **kw)
    ):
        return af.RLPolicy()


class Trial:
    def __init__(self, sim, store):
        self.sim = sim
        self.store = store
        self.pos = self.start = (0, 0, 0)
        self.unread = True
        self.start_img = sim.image
        self.path = [self.start]

    @staticmethod
    def clip(point):
        return tuple(int(round(float(x))) for x in point)

    def move(self, point):
        self.pos = self.clip(point)
        return self.pos

    def take(self, p):
        if self.sim.steps_remaining:
            self.path.append(p)
        return self.sim.acquire(*p)

    def value(self, name, p):
        p = self.clip(p)
        if self.unread and p == self.start:
            image = self.start_img
            self.unread = False
        else:
            image = self.take(p)
        key = hashlib.sha256(image).digest()
        row = self.store.setdefault(key, {})
        if name not in row:
            if name == "measure__variance_med3":
                row[name] = float(cv2.medianBlur(image, 3).astype("f8").var())
            else:
                gray = image.astype("f8")
                variance = float(gray.var())
                row["measure__variance"] = variance
                row["measure__normvar"] = variance / max(float(gray.mean()), 1.0e-9) ** 2
        return row[name]

    def run(self, key, seed, policy):
        try:
            if key == "onnx":
                builder = af.ObservationBuilder(policy.meta)
                image = self.start_img
                delta = self.start
                while True:
                    values = self.store.setdefault(hashlib.sha256(image).digest(), {})
                    if "features" not in values:
                        values["features"] = policy.features(af.prepare_roi(image, policy.image_hw))
                    idx = policy.act(builder.build(values["features"], step_delta=delta))
                    if idx == policy.stop_action:
                        break
                    axis, amount = policy.moves[idx]
                    delta = tuple(amount if a == axis else 0 for a in "ZXY")
                    image = self.take(tuple(x + y for x, y in zip(self.sim.rel_pos, delta)))
            else:
                name, params = CONFIG[key]
                final = self.clip(METHODS[name]["fn"](self, params, np.random.default_rng(seed)))
                if final != self.sim.rel_pos:
                    self.take(final)
            self.sim.stop()
        except EpisodeDone:
            pass
        e = self.sim.result
        assert e and e.steps == len(self.path) and self.sim.rel_pos == self.path[-1]
        return dict(outcome=e.outcome, paid=e.steps - int(e.outcome == "left_area"), path=self.path)


def job(args):
    v, where, fast = args
    vid = f"vol_{v:02}"
    start = time.perf_counter()
    dest = where / (vid + ".json.gz")
    if dest.exists():
        r = read(dest)
        assert r["source"] == sha(__file__) and r["volume"] == v
        return
    cv2.setNumThreads(1)
    sim = SEMSimulator(DATA, volume_id=vid, max_steps=20, open_world_margin=2)
    if fast:
        sim._render_at = lru_cache(maxsize=1300)(sim._render_at)
    policy = init_ppo()
    with (DATA / "volumes.csv").open(encoding="utf-8-sig") as file:
        meta = next(r for r in csv.DictReader(file) if r["volume_id"] == vid)
    h = int(meta["grid_size"]) // 2
    pts = list(itertools.product(range(-h, h + 1), repeat=3))
    store = {}
    runs = {k: [] for k in CONFIG}
    for i, p in enumerate(pts):
        for k in CONFIG:
            sim.reset(volume_id=vid, start=p, seed=42)
            t = Trial(sim, store if fast else {})
            r = t.run(k, [42, v, i], policy)
            r["path"] = [tuple(a + b for a, b in zip(p, u)) for u in r["path"]]
            assert r["path"][-1] == sim.result.final_offset
            assert (r["outcome"] == "success") == (
                r["path"][-1] == (0, 0, 0) and r["outcome"] not in ("truncated", "left_area")
            )
            runs[k].append(r)
    save(
        dest,
        dict(
            volume=v,
            seconds=time.perf_counter() - start,
            source=sha(__file__),
            methods=CONFIG,
            policy=sha(Path(policy.bundle_dir) / "policy.onnx"),
            data=sha(DATA / "volumes.csv"),
            runs=runs,
        ),
    )
    print(v, len(pts), round(time.perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", type=Path, default=ROOT / "reproduced" / "references")
    a.add_argument("--volumes", type=int, nargs="+", default=list(range(1, 41)))
    a.add_argument("--workers", type=int, default=6)
    a.add_argument("--no-cache", action="store_true")
    x = a.parse_args()
    x.out.mkdir(exist_ok=True, parents=True)
    for k, item in CONFIG.items():
        if item:
            assert item[1] in METHODS[item[0]]["grid"], k
    with ProcessPoolExecutor(x.workers) as pool:
        list(pool.map(job, [(v, x.out, not x.no_cache) for v in x.volumes]))
