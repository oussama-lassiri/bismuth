"""Standard library only; runs on the login node before anything is submitted."""

import tempfile
import unittest
from pathlib import Path

from experiment import artifact, freeze, schedule
from paired import score
from roster import BLOCKS, CASES, INCUMBENTS, basis, blocks, library, ours, roster
from validate import resident_quda


class Contract(unittest.TestCase):
    def test_roster(self):
        for case, c in CASES.items():
            arms = roster(case)
            rivals = [a for a in arms if not ours(a)]
            self.assertEqual(len({arms[a] for a in rivals}), len(rivals))
            self.assertEqual({blocks(a) for a in arms if ours(a)}, {0, *BLOCKS})
            self.assertEqual({library(a) for a in arms if ours(a)}, {"bin/duet", "bin/duet2"})
            self.assertTrue(set(INCUMBENTS[case]) <= set(arms) and "bicg-h16" in INCUMBENTS[case])
            for n, fields in c.fields.items():
                self.assertEqual(len(set(fields)), 3)
                self.assertEqual(len({basis(case, f, n) for f in fields}), 3 if c.laph else 1)
                for a in arms.values():
                    if a.levels:
                        dims = [n, n, n, 2 * n]
                        for block in [[a.block, 4, 4, 4], [2, 1, 1, 2]][: a.levels - 1]:
                            self.assertTrue(all(x % (2 * b) == 0 for x, b in zip(dims, block)))
                            dims = [x // b for x, b in zip(dims, block)]
        # Hopping parameter of the Em1 ensemble
        self.assertAlmostEqual(0.5 / (4 + float(CASES["em1"].mass)), 0.13270, places=12)

    def test_inputs_are_this_campaign(self):
        for n in (8, 24):
            names = [l.split()[1] for l in Path(f"inputs{n}.sha256").read_text().splitlines()]
            want = {x for case, c in CASES.items() for f in c.fields[n] for x in (f, basis(case, f, n))}
            self.assertEqual(sorted(names), sorted(want))

    def test_freeze(self):
        for case in CASES:
            costs = dict.fromkeys(roster(case), 10.0)
            costs.update({"DUET2-z3": 1, "bicg-h8": 2, "bicg-s16": 3})
            picked = freeze(case, costs)
            self.assertEqual(picked[:3], ["DUET2-z3", "bicg-h8", "bicg-s16"])
            self.assertEqual(sum(map(ours, picked)), 1)
            self.assertTrue(set(INCUMBENTS[case]) <= set(picked))
            for bad in (float("nan"), float("inf"), -1, 0):
                with self.assertRaises(ValueError):
                    freeze(case, dict(costs, DUET1=bad))
            with self.assertRaises(ValueError):  # no QUDA setting left
                freeze(case, {a: 1.0 for a in costs if ours(a)})
            with self.assertRaises(ValueError):  # no Duet engine left
                freeze(case, {a: 1.0 for a in costs if not ours(a)})
            with self.assertRaises(ValueError):  # every incumbent rejected
                freeze(case, {a: 1.0 for a in costs if a not in INCUMBENTS[case]})

    def test_balance_and_score(self):
        arms = ["DUET2-z2", "bicg-h16", "new", "mg-k24"]
        rows = []
        for i in (1, 2):
            visits = list(schedule(arms, i))
            self.assertEqual(len(visits), 4 * len(arms))
            for step, r, a in visits:
                if step == "measure":
                    rows.append((i, r, a, 10 if ours(a) else 8 if (a == "new" and i == 2) else 25))
        for r in range(3):
            orders = [[a for f, k, a, _ in rows if k == r and f == i] for i in (1, 2)]
            self.assertEqual(orders[0], list(reversed(orders[1])))
        args = (arms[0], arms[1:], [1, 2], range(3))
        self.assertEqual(score(*args, rows)[1:], ((2, "new"), 1.25))
        for invalid in (rows[:-1], rows + rows[:1]):
            with self.assertRaises(ValueError):
                score(*args, invalid)

    def test_device_contract(self):
        cache = "Loaded 200 sets of cached parameters from cache/tunecache.tsv"
        gpu = "RESIDENT input=2 output=2"
        resident_quda([gpu, cache], "measure")
        for bad in ([cache], [gpu], [cache, "RESIDENT input=1 output=2"], [gpu, cache, "WARNING: Autotuning disabled"]):
            with self.assertRaises(ValueError):
                resident_quda(bad, "measure")

    def test_immutable_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "frozen.json"
            artifact(path, {"selected": ["DUET2-z2"]}, False)
            artifact(path, {"selected": ["DUET2-z2"]}, True)
            with self.assertRaises(FileExistsError):
                artifact(path, {"selected": ["DUET2-z2"]}, False)
            with self.assertRaises(ValueError):
                artifact(path, {"selected": ["DUET1"]}, True)


if __name__ == "__main__":
    unittest.main()
