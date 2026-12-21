"""Mutation tests for the actual per-mass audit and scored logs."""

import json
import re
import sys
import unittest
from pathlib import Path

from check import validate

mass = sys.argv.pop() if __name__ == "__main__" else "light"
if mass not in ("light", "charm"):
    raise SystemExit("choose light or charm")
rival = "MG" if mass == "light" else "HALF"


def sample(arm, trial=0):
    return Path(f"slice-{mass}/{arm}-{trial}.log").read_text(errors="replace").splitlines()


def change(arm, key, value):
    lines = sample(arm)
    index = next(i for i, line in enumerate(lines) if line.startswith("TILE "))
    tile = json.loads(lines[index][5:])
    tile[key] = value
    lines[index] = "TILE " + json.dumps(tile)
    return lines


class Guards(unittest.TestCase):
    def reject(self, lines, arm, audit=False):
        with self.assertRaises(ValueError):
            validate(lines, arm, audit, mass)

    def test_labels(self):
        for arm in ("DUET", "REPLAY", rival):
            validate(sample(arm), arm, False, mass)
            for alias in ("DUET", "REPLAY", rival):
                if arm != alias:
                    self.reject(sample(arm), alias)

    def test_contract(self):
        lines = sample(rival)
        key = "n_level = 2" if rival == "MG" else "clover_cuda_prec_sloppy = 2"
        lines.remove(key)
        self.reject(lines, rival)

    def test_tuning(self):
        self.reject(change(rival, "tune_entries_after", -1), rival)

    def test_bad_lane(self):
        for value in (float("nan"), 1.01e-10, -1):
            self.reject(change(rival, "true_res", [0.0] * 15 + [value]), rival)
            self.reject(change("REPLAY", "worst", value), "REPLAY")

    def test_fallback(self):
        for arm in ("DUET", "REPLAY"):
            self.reject(change(arm, "switches", 1), arm)

    def test_training(self):
        lines = sample("REPLAY")
        plan = next(l for l in lines if l.startswith("LEARNED "))
        lines.remove(plan)
        self.reject(lines, "REPLAY")
        for key, value in {
            "retries": 1,
            "weights": 0,
            "residual": "nan",
            "lane": 16,
            "shifts": 0,
            "train_ms": 0,
            "tiles": 49,
        }.items():
            bad = re.sub(key + r"=\S+", f"{key}={value}", plan)
            self.reject(lines + [bad], "REPLAY")

    def test_audit(self):
        for arm in ("REPLAY", rival):
            lines = sample(arm, -1)
            validate(lines, arm, True, mass)
            self.reject(lines, arm)
            del lines[next(i for i, l in enumerate(lines) if l.startswith("VERIFY workers="))]
            self.reject(lines, arm, True)


if __name__ == "__main__":
    unittest.main()
