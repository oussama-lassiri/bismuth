#!/usr/bin/env python3
"""Stage 4: full-configuration time accounting from results/summary_nev200.json (run summarize.py first).
Every number is tagged M (measured directly) or X (extrapolated from a measured rate; the formula is printed)."""
import json, sys
from pathlib import Path

res = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent / "results")
S = json.loads((res / "summary_nev200.json").read_text())
SLICES, RHS = 48, 800
TOTAL = SLICES * RHS  # 38,400 equations per configuration

def hms(sec):
    if sec < 120: return f"{sec:.1f} s"
    if sec < 7200: return f"{sec/60:.1f} min"
    return f"{sec/3600:.2f} h"

out = {}
# ---- Step A
for bc in ("per", "opn"):
    for q in ("charm", "light"):
        key = f"{bc}_{q}_nev200"
        s1 = S["stage1"].get(key, {})
        sl = s1.get("gpu_slice", [])
        warm = [x for x in sl if x["state"] == "warm"] or sl
        if sl:
            slice_s = warm[0]["wall_ms"] / 1e3
            setup_s = s1["gpu_ctx"][0]["ctx_setup_ms"] / 1e3 + s1["gpu_setup"][0]["op_build_ms"] / 1e3
            out[f"A_gpu_{bc}_{q}"] = {"per_config_s": setup_s + SLICES * slice_s, "slice_s": slice_s, "ms_per_rhs": slice_s * 1e3 / RHS,
                                      "tag": f"X = {setup_s:.1f} s setup + 48 x {slice_s:.1f} s measured {'warm' if warm is not sl else 'cold'} slice",
                                      "scope": "solve + reconstruct + FP64 residual + V^H X projection to all 48 sinks + transfer"}
        s2 = S["stage2"].get(key, {})
        if s2.get("cpu_solve"):
            sol = s2["cpu_solve"][0]["ms_per_rhs"]; prj = s2["cpu_projection"][0]["ms_per_rhs"]
            out[f"A_cpu_{bc}_{q}"] = {"per_config_s": TOTAL * (sol + prj) / 1e3, "solve_only_s": TOTAL * sol / 1e3, "ms_per_rhs": sol, "proj_ms_per_rhs": prj,
                                      "tag": f"X = 38,400 x ({sol:.0f} ms solve + {prj:.1f} ms projection), rates from 16 measured equations"}
        if s2.get("gpu_solve_only"):
            w = [x for x in s2["gpu_solve_only"] if x["pass"] == "warm"][0]
            out[f"gpu_solve_only_{bc}_{q}"] = {"ms_per_rhs_wall": w["ms_per_rhs_wall"], "ms_per_rhs_device": w["ms_per_rhs_device"]}
for tag, e in S["openqcd"].items():
    if e.get("sec_per_rhs"):
        out[f"A_openqcd_{tag}"] = {"per_config_s": TOTAL * e["sec_per_rhs"], "ms_per_rhs": e["sec_per_rhs"] * 1e3,
                                   "tag": f"X = 38,400 x {e['sec_per_rhs']*1e3:.0f} ms (16 measured equations; solve only, no projection)"}
# ---- Step B
t3 = S["stage3"]
def best(prefix, engines):
    c = [(t3[f"{prefix}_{e}"]["per_table_ms"], e) for e in engines if f"{prefix}_{e}" in t3]
    return min(c) if c else (None, None)
B = {}
for size, pre_single, pre_batch in ((800, "single_n800", "batch6_n800"), (1300, "single_n1300", None)):
    for name, engines in (("OpenBLAS", ["ob-outer", "ob-inner"]), ("oneMKL", ["mkl-outer", "mkl-inner"]), ("Bismuth CPU", ["bismuth"]),
                          ("Bismuth GPU", ["gpu"]), ("Bismuth CPU+GPU", ["dynamic"])):
        one, e1 = best(pre_single, engines)
        rate, eb = best(pre_batch, engines) if pre_batch else (None, None)
        if one is None and rate is None: continue
        r = rate if rate is not None else one
        B[f"{name}_{size}"] = {"single_table_ms": one, "single_engine": e1, "batch_per_table_ms": rate, "batch_engine": eb,
                               "pairs_1_s": (one if one is not None else r) / 1e3, "pairs_48_s": 48 * r / 1e3, "pairs_288_s": 288 * r / 1e3}
out["B"] = B
(res / "projection_nev200.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    if k == "B":
        for kk, vv in v.items():
            one = vv["single_table_ms"]
            print(f"B {kk:22} 1 pair {(f'{one:.1f} ms') if one is not None else '-':>10}  48 pairs {hms(vv['pairs_48_s']):>9}  288 pairs {hms(vv['pairs_288_s']):>9}  ({vv['single_engine']}/{vv['batch_engine']})")
    else:
        print(f"{k:28} {hms(v['per_config_s']) if 'per_config_s' in v else '':>10}  {v.get('tag', '')}  {v.get('ms_per_rhs', '')}")
