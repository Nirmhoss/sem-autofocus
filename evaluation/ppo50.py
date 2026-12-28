"""Separate sensitivity check with 50 steps. Verify all 20-step prefixes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2

from .benchmark import DATA, ROOT, TARGET, SEMSimulator, Trial, init_ppo, read, save, sha


def one(job):
    v, folder = job
    file = vid = f"vol_{v:02}"
    file += ".json.gz"
    cv2.setNumThreads(1)
    ref = read(TARGET / file)["runs"]["onnx"]
    sim = SEMSimulator(DATA, volume_id=vid, max_steps=50, open_world_margin=2)
    sim._render_at = lru_cache(maxsize=1300)(sim._render_at)
    policy = init_ppo()
    cache = {}
    rows = []
    for i, r in enumerate(ref):
        p = r["path"][0]
        if r["outcome"] != "truncated":
            rows.append(r)
            continue
        sim.reset(volume_id=vid, start=tuple(p), seed=42)
        trial = Trial(sim, cache)
        result = trial.run("onnx", [42, v, i], policy)
        result["path"] = [[x + y for x, y in zip(p, u)] for u in trial.path]
        assert result["path"][:20] == r["path"] and len(result["path"]) > 20
        rows.append(result)
    save(folder / file, dict(volume=v, source=sha(__file__), runs=rows))
    print(v, sum(r["outcome"] == "success" for r in rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "reproduced" / "ppo50")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(one, [(v, args.out) for v in range(1, 41)]))
