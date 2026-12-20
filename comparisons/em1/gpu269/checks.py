"""Offline regression checks from real smoke logs. Run after the profile job."""

import copy
import json
import math
import unittest
from collections import Counter
from pathlib import Path
from statistics import mean

import screen
import slices
from trials import raw_samples, schedule


class Integrity(unittest.TestCase):
    def test_schedule(self):
        for phase, count in (("rank", 114), ("profile", 12), ("smoke", 19)):
            self.assertEqual(len(list(schedule(phase))), count)
        rows = list(schedule("rank"))
        for mass, size in (("charm", 12), ("light", 7)):
            arms = Counter((r["method"], r["width"]) for r in rows if r["mass"] == mass)
            self.assertEqual(len(arms), size)
            for key, n in arms.items():
                self.assertEqual(n, 6)
                orders = [
                    r["order"]
                    for r in rows
                    if r["mass"] == mass and (r["method"], r["width"]) == key
                ]
                self.assertEqual(mean(orders), (size + 1) / 2)

    def test_solver(self):
        for row in schedule("smoke"):
            s = raw_samples(Path("smoke"), row)
            screen.validate(row, s, {})
            for key, bad in (
                ("delivery_ms", -1),
                ("api_ms", math.nan),
                ("workers", 1),
                ("input", ""),
                ("cpu", [0] * 15 + [math.nan]),
            ):
                pair = copy.deepcopy(s)
                pair[1][key] = bad
                with self.assertRaises(ValueError):
                    screen.validate(row, pair, {})
            if row["method"] in ("GPU8", "GPU12", "GPU6", "FOLD8"):
                s[1]["switches"] = 1
            elif row["method"] == "CPU8":
                s[1]["pack_ms"] = 0
            else:
                s[1]["tune_entries_after"] = s[1]["tune_entries_before"] + 1
            with self.assertRaises(ValueError):
                screen.validate(dict(row, phase="rank"), s, {})

    def test_reuse(self):
        row = next(schedule("smoke"))
        pair = raw_samples(Path("smoke"), row)
        other = copy.deepcopy(pair)
        for s in other:
            s["id"] += "x"
        ids = {}
        screen.validate(row, pair, ids)
        with self.assertRaisesRegex(ValueError, "reused lane"):
            screen.validate(dict(row, batch=row["batch"] + "x"), other, ids)

    def test_slice(self):
        for mass in slices.MASSES:
            folder = Path("smoke-" + mass)
            for k, method in slices.order(mass, True):
                lines = (folder / f"{method}-{k}.log").read_text(errors="replace").splitlines()
                slices.parse(lines, method, k < 0)
                for prefix in ["SLICE COMPLETE", "TILE "] + (["VERIFY "] if k < 0 else []):
                    broken = lines.copy()
                    broken.remove(next(l for l in lines if l.startswith(prefix)))
                    with self.assertRaises(ValueError):
                        slices.parse(broken, method, k < 0)
                pos = next(i for i, s in enumerate(lines) if s.startswith("TILE "))
                tile = json.loads(lines[pos][5:])
                if method == "GPU8":
                    tile["worst"] = math.nan
                else:
                    tile["true_res"][15] = math.inf
                lines[pos] = "TILE " + json.dumps(tile)
                with self.assertRaises(ValueError):
                    slices.parse(lines, method, k < 0)


if __name__ == "__main__":
    unittest.main()
