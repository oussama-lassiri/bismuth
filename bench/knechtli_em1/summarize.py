#!/usr/bin/env python3
"""Collect every RESULT line and openQCD ms4 log into results/summary.json and print the headline numbers.
Usage: python3 -I summarize.py [results_dir] [nev]"""
import json, re, statistics, sys
from pathlib import Path

res = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent / "results")
nev = sys.argv[2] if len(sys.argv) > 2 else "200"
rows = []
for f in sorted(res.glob("*.log")):
    for line in f.read_text(errors="replace").splitlines():
        if not line.startswith("RESULT "):
            continue
        d = {"unit": f.stem}
        for m in re.finditer(r'([\w-]+)=("[^"]*"|\[[^\]]*\]|\S+)', line[7:]):
            d[m.group(1)] = m.group(2).strip('"')
        rows.append(d)

def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return x

def pick(**kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]

out = {"stage1": {}, "stage2": {}, "openqcd": {}, "stage3": {}}
# ---- Stage 1
for r in rows:
    if not r["unit"].startswith("s1_") or not r["unit"].endswith(f"nev{nev}"):
        continue
    key = r["unit"][len("s1_gpu_"):]
    out["stage1"].setdefault(key, {}).setdefault(r["what"], []).append({k: num(v) for k, v in r.items()})
# ---- Stage 2 (Bismuth)
for r in rows:
    if r["unit"].startswith("s2_bismuth_cpu") and r["unit"].endswith(f"nev{nev}"):
        key = r["unit"][len("s2_bismuth_cpu_"):]
        out["stage2"].setdefault(key, {}).setdefault(r["what"], []).append({k: num(v) for k, v in r.items()})
# ---- Stage 2 (openQCD ms4)
for d in sorted((res / "ms4").glob("*")) if (res / "ms4").exists() else []:
    logs = list((d / "log").glob("*.ms4.log"))
    if not logs:
        continue
    t = logs[0].read_text()
    e = {}
    m = re.search(r"Dirac equation solved in ([0-9.e+-]+) sec per source field", t)
    e["sec_per_rhs"] = float(m.group(1)) if m else None
    m = re.search(r"Solution saved in ([0-9.e+-]+) sec", t)
    e["save_sec_per_rhs"] = float(m.group(1)) if m else None
    m = re.search(r"fully processed in ([0-9.e+-]+) sec", t)
    e["config_total_sec"] = float(m.group(1)) if m else None
    e["status_lines"] = [l for l in t.splitlines() if "status" in l.lower()][:6]
    tv = (d.parent.parent / f"s2_openqcd_{d.name}.log")
    if tv.exists():
        tt = tv.read_text(errors="replace")
        m = re.search(r"Elapsed \(wall clock\) time.*: (\S+)", tt)
        e["mpiexec_wall"] = m.group(1) if m else None
        m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", tt)
        e["max_rss_one_process_mib"] = int(m.group(1)) / 1024 if m else None
        e["import_errors"] = [l for l in tt.splitlines() if "rror" in l][:5]
    out["openqcd"][d.name] = e
# ---- Stage 3: median over rounds of each process's median
hl = {r["unit"]: r.get("foreign_cores") for r in rows if r.get("what") == "host_load" and r.get("foreign_cores")}
out["host_load"] = hl
groups = {}
for r in rows:
    if r.get("what") != "tables":
        continue
    groups.setdefault((r["kind"], r["n"], r["engine"], r["round"] == "0"), []).append(r)
for (kind, n, eng, is_ref), rs in sorted(groups.items()):
    if is_ref:
        out["stage3"][f"{kind}_n{n}_REF_{eng}"] = {"rows": rs}
        continue
    per_round = [float(r["median_ms"]) for r in rs]
    out["stage3"][f"{kind}_n{n}_{eng}"] = {
        "kind": kind, "n": int(n), "engine": eng, "rounds": len(rs),
        "round_medians_ms": per_round, "median_ms": statistics.median(per_round),
        "per_table_ms": statistics.median(per_round) / int(rs[0]["tables"]),
        "vmhwm_mib_max": max(float(r["vmhwm_mib"]) for r in rs),
        "fails_vs_mkl": sum(int(r.get("fails_vs_mkl", -1)) for r in rs),
        "rel_gt_1e12_no_floor": sum(int(r.get("rel_gt_1e-12_no_floor", -1)) for r in rs),
        "foreign_cores_max": max(float(hl.get(f"s3_{kind}_n{n}_{eng}_r{r['round']}", "nan")) for r in rs),
        "max_rel_vs_mkl": max(float(r.get("max_rel_vs_mkl", "nan")) for r in rs),
        "max_abs_vs_mkl": max(float(r.get("max_abs_vs_mkl", "nan")) for r in rs),
        "entries_checked": sum(int(r.get("entries", 0)) for r in rs),
        "note": rs[0].get("vendor", "") + " " + rs[0].get("mode", "") + " " + rs[0].get("splits", ""),
    }
(res / f"summary_nev{nev}.json").write_text(json.dumps(out, indent=1))

print("== Stage 1 (GPU slices)")
for k, v in out["stage1"].items():
    for s in v.get("gpu_slice", []):
        print(f"  {k:14} t_src={s['t_src']:<3} {s['state']:5} wall={s['wall_ms']:>10.1f} ms  ms/RHS={s['ms_per_rhs']:.3f} res={s['max_true_f64_res']:.2e}")
    for g in v.get("g5", []):
        print(f"  {k:14} g5 {g['pair']}: {g['g5_err']:.2e}")
    for c in v.get("gpu_ctx", []):
        print(f"  {k:14} ctx setup {c['ctx_setup_ms']} ms")
    for z in v.get("gpu_resources", []):
        print(f"  {k:14} VmHWM={z['vmhwm_mib']} MiB VRAM(proc)={z.get('peak_vram_proc_mib')} MiB GPU max {z.get('gpu_temp_max_c')} C, CPU max {z.get('cpu_temp_max_c')} C")
print("== Stage 2 (16-RHS sample)")
for k, v in out["stage2"].items():
    for s in v.get("cpu_solve", []):
        print(f"  Bismuth CPU {k:12} solve {s['ms_per_rhs']:.2f} ms/RHS res={s['independent_res']:.2e} iters={s['iters']}")
    for s in v.get("cpu_projection", []):
        print(f"  Bismuth CPU {k:12} projection {s['ms_per_rhs']:.2f} ms/RHS")
    for s in v.get("gpu_solve_only", []):
        print(f"  Bismuth GPU {k:12} solve-only {s['pass']}: wall {s['ms_per_rhs_wall']:.2f} device {s['ms_per_rhs_device']:.2f} ms/RHS res={s['max_true_f64_res']:.2e}")
    for s in v.get("tau_gpu_vs_cpu", []) + v.get("solution_gpu_vs_cpu", []):
        print(f"  {s['what']:22} {k:12} max_abs={s.get('max_abs_diff')} rel_to_max={s.get('rel_to_max')}")
for k, e in out["openqcd"].items():
    print(f"  openQCD {k:16} {e['sec_per_rhs']} s/RHS  (save {e['save_sec_per_rhs']} s/RHS, wall {e.get('mpiexec_wall')})")
print("== Stage 3 (tables)")
for k, v in out["stage3"].items():
    if "REF" in k:
        continue
    print(f"  {k:28} median {v['median_ms']:9.3f} ms ({v['per_table_ms']:8.3f}/table) rounds={v['round_medians_ms']} VmHWM={v['vmhwm_mib_max']:.0f} MiB fails={v['fails_vs_mkl']} relgt={v['rel_gt_1e12_no_floor']} max_rel={v['max_rel_vs_mkl']:.2e} foreign={v['foreign_cores_max']}")
print("== outside load per unit (cores)")
for u, f in sorted(hl.items()):
    if not u.startswith("s3_"): print(f"  {u:40} {f}")
