"""One resident slice per call. Audit runs are never scored."""

import json
import math
import subprocess

from trials import records, require


def parse(lines, method, audit, mass):
    require(lines.count("SLICE COMPLETE") == 1, "slice interrupted")
    suffix = (
        "/bin/" + method.lower() + "/lib269_clean.so"
        if method in ("DUET", "REPLAY")
        else ("/bin/lib269_clean.so" if method == "GPU8" else "/libquda.so")
    )
    require(any(l.startswith("LOADED ") and l.endswith(suffix) for l in lines), "slice engine")
    tiles = records(lines, "TILE ")
    require([t["k"] for t in tiles] == list(range(50)), "incomplete tiles")
    for t in tiles:
        if method in ("DUET", "GPU8", "REPLAY"):
            require(
                t["rc"] == t["switches"] == 0
                and t["degree"] == (8 if method == "GPU8" else (6 if mass == "charm" else 12))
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
