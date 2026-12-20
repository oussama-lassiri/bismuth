"""Recompute the GPU272 local decision; read-only, no CUDA device needed."""

import math
import sys
from pathlib import Path
from statistics import median

from screen import validate
from trials import raw_samples, require

from slice_check import check_slices, errors, rows

directory = Path(sys.argv[1])
ids = {}
hashes = []
methods = ["shift", "leja", "three", "crest"]
stats = {m: [] for m in methods}
gpu = set()
for tag in ["S", "F0", "F1", "F2"]:
    for method in methods:
        if tag == "S" and method in ("shift", "crest"):
            continue
        data = raw_samples(directory, {"batch": tag, "method": method, "width": 12})
        validate({"batch": tag, "method": "GPU12", "phase": "rank"}, data, ids)
        gpu.update(s["gpu_uuid"] for s in data)
        if tag != "S":
            s = data[1]
            stats[method].append((s["mv"], s["delivery_ms"] / 16, max(s["cpu"])))
            if method == "shift":
                hashes.append(s["input"])
require(len(gpu) == 1, "changed GPU")
for method, results in stats.items():
    pairs = list(zip(results, stats["shift"]))
    mr, tr = (median(x[i] / ref[i] for x, ref in pairs) for i in [0, 1])
    print(
        method,
        "mv",
        [r[0] for r in results],
        "ms/input",
        median(r[1] for r in results),
        "max_cpu",
        max(r[2] for r in results),
        "paired work/time",
        mr,
        tr,
    )
    if method in ("three", "leja"):
        print("GATE1", method, mr <= 0.85 and tr <= 0.9)


def record(lines, prefix):
    (s,) = rows(lines, prefix)
    d = dict(p.split("=") for p in s[len(prefix) :].split())
    return {k: float(v) for k, v in d.items()}


for n in [8, 24]:
    log = (directory / f"block-{n}.log").read_text()
    require(not rows(log.splitlines(), "REJECT "), "incomplete block")
    defect = record(log.splitlines(), "REFRESH ")["C_frobenius"]
    require(0 <= defect < 1e-6, "orthogonality")
    print("grid", n, "defect", defect)
    tests = log.split("\nTEST ")[1:]
    require(len(tests) == 3, "missing batches")
    passed = True
    for i, text in enumerate(tests):
        lines = text.splitlines()
        tag, digest = lines[0].split()
        require(tag == f"F{i}" and (n == 8 or digest == hashes[i]), "batch identity")
        a = record(lines, "RUN block ")
        g = record(lines, "GCRO ")
        f = record(lines, "DECISION ")["fallback_triggered"]
        require(f in [0, 1] and g["active_k_modes"] == (64 if i else 0), "state")
        require(all(0 <= x < math.inf for x in g.values()), "counters")
        require(1 <= g["cycles"] == a["rst"] <= 2 and 0 < a["mv"] <= 20, "cycles")
        (delivered,) = rows(lines, "VERIFY workers=16 ")
        err = errors(delivered)
        require(err <= 1e-10, "delivery")
        candidate = err
        if f:
            candidate = errors(rows(lines, "REJECTED_CPU ")[0])
            recovery = record(lines, "RUN recovery ")
            require(
                a["rc"] == 1 and recovery["rc"] == 0 and 0 <= recovery["worst"] <= 1e-10, "recovery"
            )
        else:
            require(a["rc"] == 0 and a["switched"] == 0 and 0 <= a["worst"] <= 1e-10, "acceptance")
        require(
            math.isclose(candidate, a["worst"], abs_tol=1e-13, rel_tol=1e-5), "CPU/GPU mismatch"
        )
        require(a["switched"] == 0 and 0 < g["gemm_proj_ms"] < math.inf, "candidate")
        require(
            (g["c_refresh_ms"] > 0) == (i == 1) and (g["ritz_setup_ms"] > 0) == (i == 0), "setup"
        )
        proj = g["gemm_proj_ms"] / 16
        hops = int(12 * a["mv"] + 11 * g["cycles"] + 48 * (g["c_refresh_ms"] > 0))
        print(
            tag,
            "mv_outer",
            a["mv"],
            "k_hops_total",
            hops,
            "projection/input",
            proj,
            "fallback",
            f,
            "candidate",
            candidate,
            "max_fp64_rel_res",
            err,
        )
        passed &= not f and (not i or (proj <= 6 and a["mv"] <= 16))
    print("GATE2", n, passed)
check_slices(directory)
print("EVIDENCE COMPLETE (not a speed pass)")
