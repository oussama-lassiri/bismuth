"""Replay the three historical measurement columns without running benchmarks."""
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
import targets


class Targets(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        rows = (Path(__file__).resolve().parents[1] / "BENCHLOG.md").read_text().splitlines()
        start = next(i for i, line in enumerate(rows) if line.startswith("| Small (1T) | 16×16×16 | f64 | 1 | 43.01 / 56.74"))
        for run in (1, 2, 3):
            with (self.path / f"{run}.log").open("w") as log:
                for line in rows[start:start + 26]:
                    fields = line.strip("|").split("|")
                    print("|" + "|".join(fields[:4] + fields[3 + run].split("/")) + "|", file=log)

    def test_historical_counts(self):
        self.assertEqual(targets.summarize(targets.load(self.path), lambda _: None),
                         {"T1": [3, 6], "T2": [0, 12], "T3": [4, 4]})

    def test_peak_and_relative_thresholds_are_both_required(self):
        key = ("Large (1T)", "", "f64", 1)
        for baseline, candidate, met in [(60, "77.51", False), (60, "77.52", True),
                                         (80, "83.99", False), (80, "84", True)]:
            self.assertEqual(targets.score(key, baseline, Decimal(candidate)), ("T1", met))

    def test_bad_evidence(self):
        log = self.path / "2.log"
        text = log.read_text()
        for bad in [text + text, text.split("\n", 1)[1]] + [
                text.replace("42.90", v, 1) for v in ("0", "nan", "-1", "inf", "bad")]:
            log.write_text(bad)
            with self.assertRaises(ValueError):
                targets.load(self.path)


if __name__ == "__main__":
    unittest.main()
