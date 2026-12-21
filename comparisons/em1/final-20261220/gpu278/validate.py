"""Re-derive settings and correctness from the engine logs."""

import json
import math
import re
from pathlib import Path
from statistics import median

from roster import CASES, basis, blocks, library, ours, roster
from trials import records, require

OURS_LIMIT = 1e-10  # full equation, recomputed by the CPU operator
# QUDA keeps tol = 1e-10 and its own even-odd residual definition. On LapH sources that residual was up to 1.19
# times smaller than the full-equation one; 1.5 leaves margin. Looser than our own limit, so this favours QUDA.
RIVAL_LIMIT = 1.5e-10


def quda_contract(lines, a, case):
    def expect(key, values):
        got = [line.split(" = ")[1] for line in lines if line.startswith(key + " = ")]
        require(got == list(map(str, values)), f"{key}: {got} expected {values}")

    revision = Path(__file__).with_name("QUDA_REVISION").read_text().strip()
    banners = [l for l in lines if l.startswith("QUDA ") and "(git " in l]
    banner = re.search(r"-([0-9a-f]{7,40})-sm_80\)", banners[0]) if len(banners) == 1 else None
    require(banner and revision.startswith(banner[1]), "QUDA version or target")
    mg = a.levels
    inv = [1 if a.method == "BiCGStab" else 2]
    expect("t_boundary", [-1])
    copies = 1 + bool(mg)
    expect("clover_csw", [format(float(CASES[case].csw), ".6g")] * copies)
    expect("kappa", [format(0.5 / (4 + float(CASES[case].mass)), ".6g")] * copies)
    expect("dslash_type", [1] * copies)
    expect("use_init_guess", [0] * copies)
    expect("compute_true_res", [1] * copies)
    expect("solve_type", ([0] if mg else []) + [2])
    expect("mass_normalization", ([0] if mg else []) + [1])
    expect("gamma_basis", ([0] if mg else []) + [3])
    expect("inv_type", ([2] if mg else []) + inv)
    expect("tol", ["1e-10"] * (2 if mg else 1))
    expect("reliable_delta", [0.1] * (2 if mg else 1))
    if a.method != "BiCGStab":
        expect("gcrNkrylov", ([10] if mg else []) + [a.restart])
    for key in ["num_src", "num_src_per_sub_partition"]:
        expect(key, ([1] if mg else []) + [a.width])
    for prefix, count in (("", 2), ("clover_", 1)):
        times = count + bool(mg)
        expect(prefix + "cuda_prec", [8] * times)
        for key in ("sloppy", "refinement_sloppy"):
            expect(prefix + "cuda_prec_" + key, [a.precision] * times)
        expect(prefix + "cuda_prec_precondition", [a.precondition] * times)
    expect("reconstruct", [18])
    for suffix in ("sloppy", "refinement_sloppy", "precondition"):
        expect("reconstruct_" + suffix, [a.recon])
    expect("n_level", [mg] if mg else [])
    if mg:
        expect("geo_block_size[i][j]", [a.block, 4, 4, 4] + [2, 1, 1, 2] * (mg - 2))
        expect("n_vec[i]", [a.vectors] + [32] * (mg - 2))
        expect("precision_null[i]", [a.precondition] * (mg - 1))
        expect("nu_pre[i]", [a.pre] + [2] * (mg - 2))
        expect("nu_post[i]", [a.post] + [2] * (mg - 2))
        expect("coarse_solver_tol[i]", [0.25] + [a.coarse_pct / 100] * (mg - 1))
        expect("setup_use_mma[i]", [1] * mg)
        expect("dslash_use_mma[i]", [0] + [int(a.mma >= 1)] * (mg - 1))
        expect("transfer_use_mma[i]", [int(a.mma >= 2)] * (mg - 1) + [0])
        expect("collapse_mrhs[i]", [0] + [int(a.mma == 3)] * (mg - 1))


def resident_quda(lines, step):
    require(not any("Autotuning disabled" in l for l in lines), "QUDA tuning disabled")
    require("RESIDENT input=2 output=2" in lines, "not device resident")
    if step == "measure":
        require(
            any("sets of cached parameters from " in l and "Loaded " in l for l in lines),
            "missing persistent QUDA cache",
        )


def validate(lines, case, arm, n, field, step, engine=None):
    a = roster(case)[arm]
    c = CASES[case]
    tune = step == "tune"
    audit = step != "measure"
    rival = not ours(arm)
    count = 12 if tune else 50
    visit = f"VISIT {field} {n} {c.mass} {a.method} {step} {n} {basis(case, field, n)} csw={c.csw}"
    require([l for l in lines if l.startswith("VISIT ")] == [visit], "wrong visit")
    lib = "lib/libquda.so" if rival else (engine or library(arm)) + "/lib269_clean.so"
    require(any(l.startswith("LOADED ") and l.endswith("/" + lib) for l in lines), "engine")
    want = [f"BLOCKS {blocks(arm)}"] if blocks(arm) else []
    require([l for l in lines if l.startswith("BLOCKS ")] == want, "block count")
    if rival:
        require([l for l in lines if l.startswith("REQUEST ")] == ["REQUEST " + a.settings()], "request")
        quda_contract(lines, a, case)
        if n == 24:
            resident_quda(lines, step)
    done = "TUNE COMPLETE" if tune else "SLICE COMPLETE"
    require(lines.count(done) == 1, "interrupted")
    (stats,) = records([l for l in lines if l != done], "SLICE ")
    require(
        stats["audit"] == int(audit)
        and 0 <= stats["projection_error"] <= 1e-10
        and all(0 < stats[k] < math.inf for k in ("ms", "setup", "warm_ms")),
        "timers or projection",
    )
    tiles = records(lines, "TILE ")
    require([t["k"] for t in tiles] == list(range(count)), "missing or repeated tile")
    limit = RIVAL_LIMIT if rival else OURS_LIMIT
    checks = [json.loads(l.split("errors=")[1]) for l in lines if l.startswith("VERIFY workers=16 ")]
    require(
        len(checks) == (count if audit else 0)
        and all(len(v) == 16 and all(0 <= e <= limit for e in v) for v in checks),
        "CPU residual",
    )
    if audit:
        stats["max_cpu"] = max(map(max, checks))
    for t in tiles:
        if rival:
            require(
                len(t["iter"]) == 16 // a.width
                and all(i > 0 for i in t["iter"])
                and len(t["true_res"]) == 16
                and all(0 <= e <= 1e-10 for e in t["true_res"])
                and 0 <= t["agreement"] <= 1e-10
                and (0 < t["mg_setup_ms"] < math.inf if a.levels else t["mg_setup_ms"] == 0),
                "QUDA tile",
            )
            if not audit or tune:
                require(
                    0 < tiles[0]["tune_entries_before"] == t["tune_entries_before"] == t["tune_entries_after"],
                    "unstable QUDA tuning",
                )
        else:
            require(
                t["rc"] == t["switches"] == t["folded"] == 0
                and t["degree"] == int(a.method[3:])
                and 0 <= t["worst"] <= OURS_LIMIT
                and t["mv"] > 0
                and t["rst"] > 0
                and 0 < t["internal_ms"] < math.inf,
                "Duet tile",
            )
    # QUDA counts BiCGStab iterations (two operator applications each); Duet counts applications.
    stats["steps"] = sum(sum(t["iter"]) / len(t["iter"]) if rival else t["mv"] for t in tiles) / count
    if tune:
        samples = [l.split() for l in lines if l.startswith("SAMPLE ")]
        require(
            [(int(i), int(k)) for _, i, k, _ in samples] == [(i, 13 * (i % 4)) for i in range(12)],
            "spin samples",
        )
        times = [float(parts[-1]) for parts in samples]
        require(all(0 < t < math.inf for t in times) and math.isclose(sum(times), stats["ms"]), "sample cost")
        # A proxy for 50 tiles, not a scored slice.
        stats["proxy_ms"] = 12.5 * median(sum(times[i : i + 4]) for i in (0, 4, 8))
    return stats
