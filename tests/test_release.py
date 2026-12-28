"""Fast checks that run from a source-only checkout."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from evaluation.analyse import RES, ROOT, records, verify_inputs
from tools.weights import install


class ReleaseTests(unittest.TestCase):
    def test_splits_and_trace_integrity(self):
        verify_inputs()

    def test_headline_results(self):
        with (RES / "summary.csv").open(encoding="utf-8") as file:
            table = {(row["tag"], row["method"]): row for row in csv.DictReader(file)}
        ours = table["cv", "physics"]
        ppo = table["cv", "onnx"]
        self.assertEqual((ours["n"], ours["success"]), ("25346", "22996"))
        self.assertEqual(int(ppo["paid"]) - int(ours["paid"]), 117594)
        self.assertEqual(int(ours["visited"]) - int(ours["success"]), 14)
        self.assertEqual(table["vol", "physics"]["n"], "6561")

    def test_demo_matches_both_recorded_trajectories(self):
        demo = ROOT / "demo"
        html = (demo / "index.html").read_text(encoding="utf-8")
        data, _ = json.JSONDecoder().raw_decode(html.split("const data=", 1)[1])
        self.assertEqual(len(data["cases"]), 5)
        for case in data["cases"]:
            split, arms = records(case["tag"], case["v"])
            self.assertEqual(case["split"], split)
            start = tuple(case["tracks"][0]["path"][0]["p"])
            radius = round(len(arms["physics"]) ** (1 / 3)) // 2
            for key, track in zip(("physics", "onnx"), case["tracks"], strict=True):
                ref = arms[key][start]
                self.assertEqual(track["status"], ref["outcome"])
                self.assertEqual([frame["p"] for frame in track["path"]], ref["path"])
                for frame in track["path"]:
                    path = demo / "frames" / f"{frame['img']:03}.png"
                    self.assertTrue(path.is_file())
                    self.assertEqual(frame["real"], max(map(abs, frame["p"])) <= radius)

    def test_cover_story(self):
        _, arms = records("vol", 32)
        row = arms["physics"][-3, 0, -3]
        hits = [i for i, p in enumerate(row["path"], 1) if p == [0, 0, 0]]
        self.assertEqual(hits, [8, 13])
        self.assertEqual(row["outcome"], "success")

    def test_reject_invalid_archive_before_writing(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            bad = folder / "test.zip"
            bad.write_bytes(b"not the frozen model")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                install(bad, ["vol0"], folder / "weights")
            self.assertFalse((folder / "weights").exists())


if __name__ == "__main__":
    unittest.main()
