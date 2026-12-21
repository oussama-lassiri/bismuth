"""Standard library; additional fault injection if run with a completed smoke directory."""

import json
import os
import tarfile
import tempfile
import unittest
from pathlib import Path

from experiment import FIELDS, artifact, freeze, schedule, score
from roster import BISMUTH, INCUMBENTS, roster
from trials import sha
from validate import quda_contract, resident_quda, validate


class Contract(unittest.TestCase):
    def test_roster_and_selection(self):
        for mass in INCUMBENTS:
            arms = roster(mass)
            self.assertEqual(
                len(set(arms.values())), len(arms) - 1
            )  # DUET and REPLAY share dispatch tag
            for n, seeds in FIELDS.items():
                self.assertEqual(len(set(seeds)), 3)
                for a in arms.values():
                    if a.levels:
                        dims = [n, n, n, 2 * n]
                        for block in [[a.block, 4, 4, 4], [2, 1, 1, 2]][: a.levels - 1]:
                            self.assertTrue(all(x % (2 * b) == 0 for x, b in zip(dims, block)))
                            dims = [x // b for x, b in zip(dims, block)]
            costs = dict.fromkeys(arms, 10)
            costs.update(REPLAY=1, **{"mg-fp32": 2, "mg-mma": 3})
            finalists = freeze(mass, costs)
            self.assertEqual(finalists[:3], ["REPLAY", "mg-fp32", "mg-mma"])
            self.assertTrue(set(INCUMBENTS[mass]).issubset(finalists))
            for bad in [float("nan"), float("inf"), -1, 0]:
                with self.assertRaises(ValueError):
                    freeze(mass, dict(costs, DUET=bad))
            del costs["mg-base"]
            with self.assertRaises(ValueError):
                freeze(mass, costs)

    def test_held_out_balance_and_score(self):
        arms = ["DUET", "default", "new", "prior"]
        rows = []
        for i in [1, 2]:
            visits = list(schedule(arms, i))
            self.assertEqual(len(visits), 4 * len(arms))
            for step, r, a in visits:
                if step == "measure":
                    rows.append(
                        (i, r, a, 10 if a == "DUET" else 8 if (a == "new" and i == 2) else 25)
                    )
        for r in range(3):
            orders = [[a for f, k, a, t in rows if k == r and f == i] for i in [1, 2]]
            self.assertEqual(orders[0], list(reversed(orders[1])))
        args = (arms[0], arms[1:], [1, 2], range(3))
        self.assertEqual(score(*args, rows)[1:], ((2, "new"), 1.25))
        for invalid in [rows[:-1], rows + rows[:1]]:
            with self.assertRaises(ValueError):
                score(*args, invalid)

    @unittest.skipUnless(os.getenv("GPU269_EVIDENCE"), "requires original GPU269 archive")
    def test_incumbent_dumps(self):
        path = os.environ["GPU269_EVIDENCE"]
        self.assertEqual(
            sha(path), "8357249e30d200ff37ba75d9d95f5a78f8baa25fc6b26254a8d5463ddc256a5e"
        )
        with tarfile.open(path) as evidence:
            for mass, arm in (("charm", "bicg-s16"), ("light", "mg-base")):
                self.assertIn(arm, INCUMBENTS[mass])
                config = roster(mass)[arm]
                for i in (-1, 0, 1, 2):
                    file = f"slice-{mass}/{config.method}-{i}.log"
                    with evidence.extractfile(file) as raw:
                        quda_contract(raw.read().decode().splitlines(), config, mass)

    def test_device_contract(self):
        cache = "Loaded 200 sets of cached parameters from cache/tunecache.tsv"
        gpu = "RESIDENT input=2 output=2"
        resident_quda([gpu], "audit")
        resident_quda([gpu, cache], "measure")
        for bad in (
            [cache],
            [gpu],
            [cache, "RESIDENT input=1 output=2"],
            [gpu, cache, "WARNING: Autotuning disabled"],
        ):
            with self.assertRaises(ValueError):
                resident_quda(bad, "measure")

    def test_immutable_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "frozen.json"
            original = {"selected": ["REPLAY", "mg-fast", "mg-base"], "raw": ["abc", "def"]}
            artifact(path, original, False)
            artifact(path, original, True)
            with self.assertRaises(FileExistsError):
                artifact(path, original, False)
            for changed in [
                dict(original, selected=["DUET", "mg-base"]),
                dict(original, raw=["xyz"]),
            ]:
                with self.assertRaises(ValueError):
                    artifact(path, changed, True)

    def test_actual_evidence(self):
        if not list(Path(".").glob("smoke-*-0/frozen.json")):
            self.skipTest("requires local tuning evidence")
        for mass in INCUMBENTS:
            folder = Path(f"smoke-{mass}-0")
            if not (folder / "frozen.json").is_file():
                continue

            def check(arm, lines, mass=mass):
                validate(lines, mass, arm, 8, FIELDS[8][0], "tune")

            for arm in roster(mass):
                lines = (folder / f"tune-0-{arm}.log").read_text().splitlines()
                check(arm, lines)
                for key in ["VERIFY workers=", "SAMPLE ", "TILE ", "VISIT "]:
                    i = next(i for i, l in enumerate(lines) if l.startswith(key))
                    with self.assertRaises(ValueError):
                        check(arm, lines[:i] + lines[i + 1 :])
                i = next(i for i, l in enumerate(lines) if l.startswith("TILE "))
                tile = json.loads(lines[i][5:])
                if arm in BISMUTH:
                    tile["switches"] = 1
                else:
                    tile["true_res"][-1] = float("nan")
                    for prefix in [
                        "reconstruct_sloppy = ",
                        "QUDA 1.",
                        "gamma_basis = ",
                        "dslash_type = ",
                        "reliable_delta = ",
                        "t_boundary = ",
                        "kappa = ",
                        "cuda_prec_sloppy = ",
                    ]:
                        with self.assertRaises(ValueError):
                            check(arm, [l for l in lines if not l.startswith(prefix)])
                    if roster(mass)[arm].levels:
                        with self.assertRaises(ValueError):
                            check(
                                arm, [l for l in lines if not l.startswith("dslash_use_mma[i] = ")]
                            )
                with self.assertRaises(ValueError):
                    check(arm, lines[:i] + ["TILE " + json.dumps(tile)] + lines[i + 1 :])

    def test_scored_guards(self):
        paths = list(Path(".").glob("smoke-*-*/measure-*.json"))
        if not paths:
            self.skipTest("requires measured smoke evidence")
        for path in paths:
            _, mass, index = path.parent.name.split("-")
            arm = json.loads(path.read_text())["arm"]
            lines = path.with_suffix(".log").read_text().splitlines()

            def check(data, mass=mass, arm=arm, index=index):
                validate(data, mass, arm, 8, FIELDS[8][int(index)], "measure")

            check(lines)
            i = max(i for i, l in enumerate(lines) if l.startswith("TILE "))
            tile = json.loads(lines[i][5:])
            if arm not in BISMUTH:
                tile["tune_entries_after"] += 1
            else:
                tile["worst"] = 1.01e-10
            with self.assertRaises(ValueError):
                check(lines[:i] + ["TILE " + json.dumps(tile)] + lines[i + 1 :])
            with self.assertRaises(ValueError):
                check([l for l in lines if l != "SLICE COMPLETE"])
            if arm == "REPLAY":
                with self.assertRaises(ValueError):
                    check([l.replace("retries=0", "retries=1") for l in lines])


if __name__ == "__main__":
    unittest.main()
