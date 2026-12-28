import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def table(name):
    return list(csv.DictReader((ROOT / "results" / (name + ".csv")).open(encoding="utf8")))


data = dict(summary=table("summary"), volumes=table("by_volume"), folds=table("by_split"))
(ROOT / "demo/report.html").write_text(
    (ROOT / "tools/report.template")
    .read_text(encoding="utf8")
    .replace("/*DATA*/", json.dumps(data)),
    encoding="utf8",
)
