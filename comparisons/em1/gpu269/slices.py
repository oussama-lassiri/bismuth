"""One resident slice per call. Audit runs are never scored."""

import json
import math
import subprocess
import sys
from pathlib import Path
from statistics import median

from trials import MASSES, RIVAL, build_hashes, launch, records, require, sha


def order(mass, small):
    methods = ["GPU8", RIVAL[mass]]
    for k in range(-1, 1 if small else 3):
        for method in methods if (k + (mass == "light")) % 2 == 0 else methods[::-1]:
            yield k, method


def parse(lines, method, audit):
    require(lines.count("SLICE COMPLETE") == 1, "slice interrupted")
    tiles = records(lines, "TILE ")
    require([t["k"] for t in tiles] == list(range(50)), "incomplete tiles")
    for t in tiles:
        if method == "GPU8":
            require(
                t["rc"] == t["switches"] == 0
                and t["degree"] == 8
                and t["folded"] == 0
                and 0 <= t["worst"] <= 1e-10
                and t["mv"] > 0
                and t["rst"] > 0,
                "Bismuth residual",
            )
        else:
            require(
                len(t["iter"]) == 1
                and t["iter"][0] > 0
                and len(t["true_res"]) == 16
                and all(0 <= x <= 1e-10 for x in t["true_res"])
                and 0 <= t["agreement"] <= 1e-10
                and (t["mg_setup_ms"] > 0) == (method == "MG"),
                "QUDA tile",
            )
            if not audit:
                require(t["tune_entries_before"] == t["tune_entries_after"], "scored tuning")
    (stats,) = records([line for line in lines if line != "SLICE COMPLETE"], "SLICE ")
    require(
        stats["audit"] == audit
        and 0 < stats["setup"] < math.inf
        and 0 < stats["ms"] < math.inf
        and 0 <= stats["projection_error"] <= 1e-10,
        "slice result",
    )
    checks = [
        json.loads(line.split("errors=")[1])
        for line in lines
        if line.startswith("VERIFY workers=16 ")
    ]
    require(
        len(checks) == (50 if audit else 0)
        and all(len(c) == 16 and all(0 <= x <= 1e-10 for x in c) for c in checks),
        "CPU checks",
    )
    if checks:
        stats["max_cpu"] = max(map(max, checks))
    return stats


def compare(n, ref, path):
    error = float(subprocess.check_output(["bin/bench_openblas_compare", str(2 * n), ref, path]))
    require(0 <= error <= 1e-8, "table error")
    return error


def run(folder, mass, small):
    n, field = (8, "0x526600") if small else (24, "0x526601")
    (folder / "tuning").mkdir(parents=True)
    identity = {"basis": sha("basis" + str(n)), "field": sha(field), "start": n}
    refs = {}
    with (folder / "tables.jsonl").open("x") as f:
        for k, method in order(mass, small):
            name = f"{method}-{k}"
            report = folder / (name + ".table")
            args = [field, n, MASSES[mass], method, "audit" if k < 0 else "measure", report, n]
            lines = launch(folder, name, "slice", args)
            stats = parse(lines, method, k < 0)
            require(report.stat().st_size == 2 * n * 800 * 800 * 16, "report size")
            if k < 0:
                refs[method] = report
            errors = {key: compare(n, ref, report) for key, ref in refs.items()}
            row = dict(
                mass=mass,
                method=method,
                trial=k,
                sha=sha(report),
                errors=errors,
                **identity,
                **stats,
            )
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            print(
                "CHECKED", method, k, "ms", stats["ms"], "table", max(errors.values()), flush=True
            )
            if k >= 0:
                report.unlink()  # only this checked transient; retain both independent references


def analyze(folder, mass, small):
    rows = [json.loads(l) for l in (folder / "tables.jsonl").read_text().splitlines()]
    require(
        [(r["trial"], r["method"]) for r in rows] == list(order(mass, small)), "incomplete schedule"
    )
    require(len({(r["field"], r["basis"], r["start"]) for r in rows}) == 1, "input mismatch")
    manifest = build_hashes()
    n = 8 if small else 24
    require(
        rows[0]["start"] == n
        and rows[0]["basis"] == manifest[f"basis{n}"]
        and rows[0]["field"] == manifest["0x526600" if small else "0x526601"],
        "wrong input",
    )
    times = {"GPU8": [], RIVAL[mass]: []}
    for i, r in enumerate(rows):
        method, k = r["method"], r["trial"]
        require(len(bytes.fromhex(r["sha"])) == 32, "bad table fingerprint")
        stats = parse(
            (folder / f"{method}-{k}.log").read_text(errors="replace").splitlines(), method, k < 0
        )
        require(
            all(r[key] == value for key, value in stats.items()) and r["mass"] == mass,
            "log mismatch",
        )
        require(
            set(r["errors"]) == ({method} if not i else set(times))
            and all(0 <= x <= 1e-8 for x in r["errors"].values()),
            "column disagreement",
        )
        if k >= 0:
            times[method].append(stats["ms"] / 1000)
    ratios = [a / b for a, b in zip(times["GPU8"], times[RIVAL[mass]])]
    print("SLICE_SECONDS", mass, times, "paired", ratios)
    if not small:
        print("DECISION", mass, "resident_800", median(ratios), "lead", median(ratios) < 1)
    print("COMPLETE", folder, "800 inputs per report")


if __name__ == "__main__":
    mass = sys.argv[1]
    small = "small" in sys.argv
    folder = Path(("smoke-" if small else "slice-") + mass)
    if "replay" not in sys.argv:
        run(folder, mass, small)
    analyze(folder, mass, small)
