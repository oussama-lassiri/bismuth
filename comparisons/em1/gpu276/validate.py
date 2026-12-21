"""Re-derive settings and correctness from actual GPU276 engine logs."""

import json
import math
import re
from pathlib import Path
from statistics import median

from roster import BISMUTH, roster
from trials import MASSES, records, require


def quda_contract(lines, a, mass):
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
    expect("clover_csw", [1.769] * copies)
    expect("kappa", [format(0.5 / (4 + float(MASSES[mass])), ".6g")] * copies)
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


def validate(lines, mass, arm, n, field, step):
    a = roster(mass)[arm]
    tune = step == "tune"
    audit = step != "measure"
    rival = arm not in BISMUTH
    count = 12 if tune else 50
    visit = f"VISIT {field} {n} {MASSES[mass]} {a.method} {step} {n}"
    require([l for l in lines if l.startswith("VISIT ")] == [visit], "wrong visit")
    lib = {
        "DUET": "bin/duet/lib269_clean.so",
        "REPLAY": "bin/replay/lib269_clean.so",
        "GPU8": "bin/lib269_clean.so",
    }.get(arm, "lib/libquda.so")
    require(any(l.startswith("LOADED ") and l.endswith("/" + lib) for l in lines), "engine")
    if rival:
        require(
            [l for l in lines if l.startswith("REQUEST ")] == ["REQUEST " + a.settings()], "request"
        )
        quda_contract(lines, a, mass)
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
    checks = [
        json.loads(l.split("errors=")[1]) for l in lines if l.startswith("VERIFY workers=16 ")
    ]
    require(
        len(checks) == (count if audit else 0)
        and all(len(c) == 16 and all(0 <= e <= 1e-10 for e in c) for c in checks),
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
                    0
                    < tiles[0]["tune_entries_before"]
                    == t["tune_entries_before"]
                    == t["tune_entries_after"],
                    "unstable QUDA tuning",
                )
        else:
            require(
                t["rc"] == t["switches"] == t["folded"] == 0
                and t["degree"] == int(a.method[3:])
                and 0 <= t["worst"] <= 1e-10
                and t["mv"] > 0
                and t["rst"] > 0
                and 0 < t["internal_ms"] < math.inf,
                "Bismuth tile",
            )
    learned = [l for l in lines if l.startswith("LEARNED ")]
    require(len(learned) == int(arm == "REPLAY"), "teacher count")
    training = 0.0
    if learned:
        p = dict(item.split("=") for item in learned[0].split()[1:])
        training = float(p["train_ms"])
        require(
            int(p["tiles"]) == count
            and int(p["retries"]) == 0
            and 0 <= int(p["lane"]) < 16
            and 0 < training <= stats["ms"]
            and 0 <= float(p["residual"]) <= 3.1e-11
            and 2 <= int(p["weights"]) <= 768
            and int(p["weights"]) % 2 == 0
            and int(p["shifts"]) == sum(t["mv"] + t["rst"] - 1 for t in tiles),
            "teacher",
        )
    if tune:
        samples = [l.split() for l in lines if l.startswith("SAMPLE ")]
        require(
            [(int(i), int(k)) for _, i, k, _ in samples] == [(i, 13 * (i % 4)) for i in range(12)],
            "spin samples",
        )
        times = [float(parts[-1]) for parts in samples]
        require(
            all(0 < t < math.inf for t in times)
            and math.isclose(sum(times), stats["ms"])
            and times[0] >= training,
            "sample cost",
        )
        times[0] -= training
        # A proxy for 50 tiles, not a scored slice. Charge one training per report.
        stats["proxy_ms"] = training + 12.5 * median(sum(times[i : i + 4]) for i in (0, 4, 8))
    return stats
