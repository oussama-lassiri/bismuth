"""Offline negative controls from the two real smoke runs."""

import json
import math
import unittest
from collections import defaultdict
from pathlib import Path
from statistics import mean

from screen import validate
from slices import parse
from trials import raw_samples

from challenge import schedule


class GuardTests(unittest.TestCase):
    def test_schedule(self):
        plan = list(schedule(False))
        self.assertEqual(len(plan), 48)
        self.assertEqual(len({r["batch"] for r in plan}), 6)
        positions = defaultdict(list)
        for i, r in enumerate(plan):
            positions[(r["method"], r["width"])].append(i % 8 + 1)
        self.assertEqual(len(positions), 8)
        for pos in positions.values():
            self.assertEqual(len(pos), 6)
            self.assertEqual(mean(pos), 4.5)

    def test_solver(self):
        for row in schedule(True):
            warm, score = raw_samples(Path("smoke"), row)
            m = row["method"]
            actual = m if m in ("GPU8", "MG") else "GPU12"
            arm = dict(row, method=actual, phase="smoke")
            ids = {}
            validate(arm, [warm, score], ids)
            for key, bad in (
                ("workers", 1),
                ("api_ms", math.nan),
                ("delivery_ms", 0),
                ("input", ""),
                ("cpu", [0] * 15 + [math.nan]),
            ):
                with self.assertRaises(ValueError):
                    validate(arm, [warm, dict(score, **{key: bad})], {})
            with self.assertRaises(ValueError):
                validate(arm, [warm], {})
            with self.assertRaisesRegex(ValueError, "reused lane"):
                validate(
                    dict(arm, batch="new"), [dict(warm, id="Wnew"), dict(score, id="new")], ids
                )
            bad = (
                dict(score, tune_entries_after=score["tune_entries_before"] + 1)
                if m == "MG"
                else dict(score, switches=1)
            )
            with self.assertRaises(ValueError):
                validate(dict(arm, phase="rank"), [warm, bad], {})

    def test_tables(self):
        for m in ("PAIR12", "MG"):
            lines = Path(f"smoke-light/{m}--1.log").read_text().splitlines()
            parse(lines, m, True)
            for prefix in ("LOADED ", "TILE ", "VERIFY ", "SLICE COMPLETE"):
                with self.assertRaises(ValueError):
                    parse([l for l in lines if not l.startswith(prefix)], m, True)
            pos = next(i for i, s in enumerate(lines) if s.startswith("TILE "))
            t = json.loads(lines[pos][5:])
            if m == "PAIR12":
                t["worst"] = math.nan
            else:
                t["true_res"][15] = math.inf
            lines[pos] = "TILE " + json.dumps(t)
            with self.assertRaises(ValueError):
                parse(lines, m, True)


if __name__ == "__main__":
    unittest.main()
