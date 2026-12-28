"""Run one live search, verify a stratified sample or replay every published path."""

import argparse
import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for n in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[n] = "1"
import cv2
import numpy as np

from physics_original_sem import Controller

# isort: split
# The controller package puts the pinned simulator on the import path.
from sem_fastgym import SEMSimulator

ROOT = Path(__file__).resolve().parent
SPLITS = json.loads((ROOT / "results/splits.json").read_text())


def group(tag, v):
    (selected,) = [k for k, c in SPLITS.items() if k.startswith(tag) and v in c["test"]]
    return selected


def vid(v):
    return f"vol_{v:02}"


def simulator(data, v):
    return SEMSimulator(Path(data), volume_id=vid(v), max_steps=20, open_world_margin=2)


def expected(tag, v):
    with gzip.open(ROOT / "results/physics" / f"{tag}_{v:02}.json.gz") as f:
        return json.load(f)


def play(policy, sim, v, p):
    sim.reset(volume_id=vid(v), start=tuple(p), seed=42)
    result = policy.run(sim)
    path = [[x + y for x, y in zip(p, u)] for u in policy.path]
    assert len(path) == result.steps and tuple(path[-1]) == result.final_offset
    return dict(
        path=path, paid=result.steps - int(result.outcome == "left_area"), outcome=result.outcome
    )


def sample(rows):
    ids = set(np.linspace(0, len(rows) - 1, 7, dtype=int).tolist())
    for status in ("success", "wrong_stop", "left_area"):
        i = next((i for i, t in enumerate(rows) if t["outcome"] == status), None)
        if i is not None:
            ids.add(i)
    for func in [min, max]:
        ids.add(func(range(len(rows)), key=lambda i: rows[i]["paid"]))
    ids.add(next(i for i, t in enumerate(rows) if t["path"][0] == [0, 0, 0]))
    return sorted(ids)


def verify(job):
    split, data, all_starts = job
    cv2.setNumThreads(1)
    ctrl = Controller(split)
    tag = split[:-1]
    results = {}
    for v in SPLITS[split]["test"]:
        sim = simulator(data, v)
        blob = expected(tag, v)
        assert blob["split"] == split
        rows = blob["runs"]
        ids = list(range(len(rows))) if all_starts else sample(rows)
        for i in ids:
            r = rows[i]
            got = play(ctrl, sim, v, r["path"][0])
            if got != r:
                raise RuntimeError((split, v, i, got, r))
        results[vid(v)] = ids
        print(split, vid(v), len(ids), "exact trace matches", flush=True)
    return split, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=os.getenv("SEM_DATA", str(ROOT / "data/sem_fastgym_v1")))
    parser.add_argument("--volume", type=int, default=32, choices=range(1, 41))
    parser.add_argument("--start", type=int, nargs=3, metavar=("Z", "X", "Y"), default=(-3, 0, -3))
    parser.add_argument("--protocol", choices=["cv", "vol", "auto"], default="auto")
    parser.add_argument("--verify", choices=("sample", "all"))
    parser.add_argument("--log", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    a = parser.parse_args()
    if not (Path(a.data) / "volumes.csv").exists():
        parser.error("Set --data to the SEM-FASTGym V1.0 directory containing volumes.csv.")
    if a.workers < 1:
        parser.error("Choose at least one worker.")
    if a.verify:
        with ProcessPoolExecutor(a.workers) as pool:
            result = dict(pool.map(verify, [(s, a.data, a.verify == "all") for s in SPLITS]))
        if a.log:
            a.log.write_text(json.dumps(result, indent=2))
        print("Matched", sum(len(q) for x in result.values() for q in x.values()), "saved paths")
        return
    v = a.volume
    tag = ("vol" if v >= 32 else "cv") if a.protocol == "auto" else a.protocol
    if tag == "vol" and v < 32:
        parser.error("Date holdout covers volumes 32 through 40.")
    split = group(tag, v)
    ref = next((r for r in expected(tag, v)["runs"] if r["path"][0] == list(a.start)), None)
    if ref is None:
        parser.error("Start must lie on the recorded grid for this volume.")
    sim = simulator(a.data, v)
    ctrl = Controller(split)
    actual = play(ctrl, sim, v, a.start)
    print(split, vid(v), "  frame   relative Z X Y       evaluation offset")
    for j, (p, rel) in enumerate(zip(actual["path"], ctrl.path), 1):
        print(f"{j:>18}   {str(rel):20} {tuple(p)}")
    print(actual["outcome"], "| paid images", actual["paid"])
    if actual != ref:
        raise RuntimeError("The recorded path differs", ref)
    print("Exact trace match")
    if a.log:
        a.log.write_text(json.dumps(actual, indent=2))


if __name__ == "__main__":
    main()
