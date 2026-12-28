"""Verify the independently rerun reference policies against all released paths."""

import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    with gzip.open(p) as f:
        return json.load(f)


def compare(a, b):
    count = 0
    for v in range(1, 41):
        filename = f"vol_{v:02}.json.gz"
        for k in ("references", "ppo50"):
            expected, got = [read(d / k / filename)["runs"] for d in (a, b)]
            if expected != got:
                raise ValueError((k, filename))
            count += len(got) if k == "ppo50" else sum(map(len, got.values()))
    return count


if __name__ == "__main__":
    print("Matched", compare(ROOT / "results", ROOT / "reproduced"), "reference episodes")
