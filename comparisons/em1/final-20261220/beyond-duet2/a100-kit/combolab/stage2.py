#!/usr/bin/env python3
"""stage2.py RACE N OUT : three solvers on the race kit's tuning inputs, through the race kit's own slice program.

duet2      the raced engine, as built in the race folder (the baseline)
comet      the Comet solver of the parallel thread (8-bit vectors), source unchanged
combined   Comet's solver with the lean 8-bit step of lean8/ in place of its own step
profile*   unscored builds that print where the solver time goes

All three use the race's FP64 projection.

Every run is its own process: 12 tiles of 16 inputs, every answer and one projection entry per input checked on
the CPU by the slice program, which stops the run on any failed check. Only the tuning field of each case is
used; the held-out fields are not touched. A run that fails is reported and the others still count."""
import json
import os
import statistics
import sys
from pathlib import Path

race, n, out = Path(sys.argv[1]).resolve(), int(sys.argv[2]), Path(sys.argv[3]).resolve()
here = Path(__file__).resolve().parent
sys.path.insert(0, str(race))
os.chdir(race)
from roster import CASES, basis, roster  # noqa: E402
from trials import launch  # noqa: E402

Z = {"em1": 3, "light": 3, "charm": 6}
SCORED = [("duet2", race / "bin/duet2"), ("comet", here / "bin/comet"), ("combined", here / "bin/combined")]
PROFILES = [("profile2", race / "bin/profile2"), ("profile-comet", here / "bin/profilec"),
            ("profile-combined", here / "bin/profilecombined")]
med = statistics.median
rows = {}


def run(case, name, engine):
    c = CASES[case]
    field = c.fields[n][0]
    arm = "DUET2-z%d" % Z[case]
    if not (engine / "lib269_clean.so").is_file():
        print("STAGE2", case, name, "NOT BUILT", flush=True)
        return
    log = out / ("%s-%s.log" % (case, name.replace("+", "-")))
    args = [field, n, c.mass, c.tag, "tune", out / "none", n, basis(case, field, n)]
    code = launch(log, args, case, arm, roster(case)[arm], n == 8, engine=str(engine))
    lines = log.read_text(errors="replace").splitlines()
    tiles = [json.loads(s[5:]) for s in lines if s.startswith("TILE ")]
    whole = [float(s.split()[3]) for s in lines if s.startswith("SAMPLE ")]
    slices = [json.loads(s[6:]) for s in lines if s.startswith("SLICE ")]
    if code or "TUNE COMPLETE" not in lines or len(tiles) != 12 or len(whole) != 12 or len(slices) != 1:
        last = [s for s in lines if s.strip()] or ["no output"]
        print("STAGE2", case, name, "FAILED exit", code, "tiles", len(tiles), "last:", last[-1][:150], flush=True)
        return
    loaded = [s.split()[-1] for s in lines if s.startswith("LOADED ") and s.endswith("lib269_clean.so")]
    try:
        right = len(loaded) == 1 and Path(loaded[0]).samefile(engine / "lib269_clean.so")
    except OSError:
        right = False
    if not right:
        print("STAGE2", case, name, "FAILED: the run loaded another engine library:", loaded, flush=True)
        return
    row = {"solver": med(t["internal_ms"] for t in tiles), "tile": med(whole), "steps": med(t["mv"] for t in tiles),
           "checks": med(t["rst"] for t in tiles), "worst": max(t["worst"] for t in tiles),
           "projection": slices[0]["projection_error"], "switches": sum(t["switches"] for t in tiles),
           "failed": sum(t["rc"] != 0 for t in tiles)}
    row["clean"] = (row["switches"] == 0 and row["failed"] == 0 and 0 <= row["worst"] <= 1e-10
                    and 0 <= row["projection"] <= 1e-10)
    rows[case, name] = row
    print("STAGE2 %s %s solver_ms %.2f tile_ms %.2f steps %g checks %g worst %.3e projection %.2e fallbacks %d %s" % (
        case, name, row["solver"], row["tile"], row["steps"], row["checks"], row["worst"], row["projection"],
        row["switches"], "clean" if row["clean"] else "NOT CLEAN"), flush=True)
    prof = [json.loads(s[s.index("{"):]) for s in lines if s.startswith("PROFILE")]
    if prof:
        keys = ["start", "hops", "last", "defect", "final"]
        print("STAGE2 %s %s breakdown_ms %s" % (
            case, name, " ".join("%s %.2f" % (k, med(p[k] for p in prof)) for k in keys)), flush=True)


for group in (SCORED, PROFILES):
    for case in CASES:
        for name, engine in group:
            run(case, name, engine)
for case in CASES:
    base = rows.get((case, "duet2"))
    if not base:
        print("STAGE2 RESULT", case, "no duet2 baseline", flush=True)
        continue
    for key, label in (("solver", "solver alone"), ("tile", "whole tile")):
        parts = []
        for name, _ in SCORED[1:]:
            r = rows.get((case, name))
            if r:
                parts.append("%s %.3fx%s" % (name, base[key] / r[key], "" if r["clean"] else " (NOT CLEAN)"))
            else:
                parts.append("%s no result" % name)
        print("STAGE2 RESULT %s %s: duet2 %.2f ms; times faster than duet2: %s" % (
            case, label, base[key], ", ".join(parts)), flush=True)
    c, m = rows.get((case, "comet")), rows.get((case, "combined"))
    if c and m:
        print("STAGE2 RESULT %s combined against comet: solver %.3fx, whole tile %.3fx, steps %g against %g, checks %g against %g" % (
            case, c["solver"] / m["solver"], c["tile"] / m["tile"], m["steps"], c["steps"], m["checks"], c["checks"]), flush=True)
print("STAGE2 DONE", flush=True)
