"""Audit published outcomes using paired starts. No network or original project needed."""

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
provenance = json.loads((RES / "provenance.json").read_text())
recorders = provenance["recorders"]
splits = json.loads((RES / "splits.json").read_text())


def load(p):
    with gzip.open(p) as f:
        return json.load(f)


def export(name, rows):
    with (RES / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def records(tag, v):
    a = load(RES / "physics" / f"{tag}_{v:02}.json.gz")
    assert (
        v == a["volume"]
        and v in splits[a["split"]]["test"]
        and v not in splits[a["split"]]["train"]
    )
    b = load(RES / "references" / f"vol_{v:02}.json.gz")
    assert b["volume"] == v and b["source"] == recorders["benchmark.py"]
    d = load(RES / "ppo50" / f"vol_{v:02}.json.gz")
    assert d["volume"] == v and d["source"] == recorders["ppo50.py"]

    def keys(rows):
        index = {tuple(t["path"][0]): t for t in rows}
        if len(index) != len(rows):
            raise ValueError("Duplicate start")
        return index

    return a["split"], {
        k: keys(rows) for k, rows in dict(physics=a["runs"], **b["runs"], ppo50=d["runs"]).items()
    }


def stats(g):
    n = g["n"]
    hit = g["success"]
    return dict(
        **{
            k: g[k]
            for k in (
                "n",
                "success",
                "wrong_stop",
                "truncated",
                "left_area",
                "paid",
                "steps",
                "visited",
                "at1",
                "return_end",
                "synthetic",
                "gains",
                "losses",
                "both",
                "saved",
                "paired_saved",
                "under10",
                "under15",
                "first_hit_sum",
                "ok_paid",
            )
        },
        accuracy=hit / n,
        images=g["paid"] / n,
        actions=g["steps"] / n,
        upper=g["visited"] / n,
        when_ok=g["ok_paid"] / hit if hit else "",
        first_if_ok=g["first_hit_sum"] / hit if hit else "",
        paired_saving=g["paired_saved"] / g["both"] if g["both"] else "",
    )


def check_table(name, rows):
    """Compare every recomputed field. Bootstrap intervals require the optional NumPy run."""
    with (RES / name).open(encoding="utf-8", newline="") as stream:
        for index, (saved, computed) in enumerate(
            zip(csv.DictReader(stream), rows, strict=True), 2
        ):
            for key, value in computed.items():
                if str(value) != saved[key]:
                    raise ValueError(
                        f"{name}, row {index}, {key}: {value} differs from {saved[key]}"
                    )


def verify_inputs():
    for name, digest in provenance["traces"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Trace checksum mismatch in {name}")
    seen = []
    for split, sets in splits.items():
        train, test = set(sets["train"]), set(sets["test"])
        assert train.isdisjoint(test) and train | test == set(range(1, 41))
        if split.startswith("cv"):
            assert len(train) == 32 and len(test) == 8
            seen.extend(test)
        else:
            assert split == "vol0" and test == set(range(32, 41))
    assert sorted(seen) == list(range(1, 41))


def boot(rows):
    import numpy as np

    x = np.array([[r["gains"] - r["losses"], r["saved"], r["n"]] for r in rows])
    ix = np.random.default_rng(42).integers(len(x), size=(10000, len(x)))
    batch = x[ix].sum(1)
    lo, hi = np.percentile(batch[:, :2] / batch[:, 2:], [2.5, 97.5], axis=0)
    return dict(delta_pp_low=100 * lo[0], delta_pp_high=100 * hi[0], saved_lo=lo[1], saved_hi=hi[1])


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so validation checks are enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        action="store_true",
        help="Regenerate CSVs and bootstrap intervals (requires NumPy)",
    )
    args = parser.parse_args()
    verify_inputs()
    print("Split  Method        Exact stops    Accuracy   Images/run   Saved vs method")
    volumes = []
    totals = []
    folds = defaultdict(Counter)
    for tag in ["cv", "vol"]:
        sums = defaultdict(Counter)
        for v in range(1 if tag == "cv" else 32, 41):
            split, arms = records(tag, v)
            h = round(len(arms["physics"]) ** (1 / 3)) // 2
            starts = list(itertools.product(range(-h, h + 1), repeat=3))
            for k, rs in arms.items():
                assert set(rs) == set(starts)
                g = Counter()
                for p in starts:
                    r = rs[p]
                    ours = arms["physics"][p]
                    path = r["path"]
                    paid = r["paid"]
                    end = r["outcome"]
                    ok = end == "success"
                    win = ours["outcome"] == "success"
                    assert 1 <= paid <= len(path) <= (50 if k == "ppo50" else 20)
                    assert paid == len(path) - (end == "left_area")
                    assert all(max(map(abs, u)) <= h + 2 for u in path[:paid])
                    if end == "left_area":
                        assert max(map(abs, path[-1])) > h + 2
                    if end == "truncated":
                        assert len(path) == (50 if k == "ppo50" else 20)
                    if end in ["success", "wrong_stop"]:
                        assert ok == (path[-1] == [0, 0, 0])
                    if k == "ppo50":
                        assert path[:20] == arms["onnx"][p]["path"]
                    if k == "physics":
                        assert path[1] == [p[0] + 1, *p[1:]] and path[2] == [p[0] - 1, *p[1:]]
                    g.update(
                        n=1,
                        paid=paid,
                        steps=len(path),
                        visited=int([0, 0, 0] in path[:paid]),
                        at1=int(end in ["success", "wrong_stop"] and sum(map(abs, path[-1])) <= 1),
                        return_end=int(path[paid - 1] in path[: paid - 1]),
                        synthetic=int(any(max(map(abs, a)) > h for a in path[:paid])),
                        gains=int(win and not ok),
                        losses=int(ok and not win),
                        both=int(ok and win),
                        saved=paid - ours["paid"],
                        paired_saved=(paid - ours["paid"]) * int(win and ok),
                        under10=int(ok and paid <= 10),
                        under15=int(ok and paid <= 15),
                    )
                    g[end] += 1
                    if ok:
                        g.update(first_hit_sum=path.index([0, 0, 0]) + 1, ok_paid=paid)
                assert g["n"] == sum(
                    g[key] for key in ["success", "wrong_stop", "truncated", "left_area"]
                )
                volumes.append(dict(tag=tag, split=split, v=v, method=k, **stats(g)))
                folds[split, k].update(g)
                sums[k].update(g)
        for k, g in sums.items():
            a = [r for r in volumes if r["tag"] == tag and r["method"] == k]
            assert g["n"] == (25346 if tag == "cv" else 6561)
            totals.append(
                dict(
                    tag=tag,
                    method=k,
                    **stats(g),
                    macro=statistics.mean(r["accuracy"] for r in a),
                    **(boot(a) if args.write else {}),
                )
            )
            print(
                f"{tag:6} {k:10} {g['success']:6}/{g['n']:<6} {g['success'] / g['n']:10.2%} "
                f"{g['paid'] / g['n']:11.3f} {g['saved']:17,}"
            )
    handle = export if args.write else check_table
    handle("summary.csv", totals)
    handle("by_volume.csv", volumes)
    handle("by_split.csv", [dict(split=s, method=k, **stats(g)) for (s, k), g in folds.items()])
    print(
        "Wrote three CSVs."
        if args.write
        else "All trajectories and non-bootstrap table entries verified."
    )


if __name__ == "__main__":
    main()
