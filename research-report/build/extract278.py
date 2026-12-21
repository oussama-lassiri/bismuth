"""Add the 20 December 2026 results to numbers.json: the final GPU race and the solver test.

usage: extract278.py REPLAY.txt ENGINELAB_JOB.log NUMBERS.json
REPLAY.txt is the output of the sealed kit's `experiment.py replay` on the returned GPU278 logs.
ENGINELAB_JOB.log is the Slurm log of job 23720926. Nothing from the 18 December extraction is changed,
except that three GPU278 rows are appended to the history table.
"""
import json, re, sys
from pathlib import Path
from statistics import mean

replay, lab, out = map(Path, sys.argv[1:4])
J = json.loads(out.read_text())
V, F = J["V"], J["F"]
L = replay.read_text().splitlines()

CASES = {"em1": "Em1-like", "light": "Light", "charm": "Charm"}
NAMES = {
    "DUET1": "Duet (Bismuth, 18 Dec.)", "bicg-h16": "BiCGStab, half", "bicg-h16-r18": "BiCGStab, half, full links",
    "bicg-h16-r8": "BiCGStab, half, 8-number links", "bicg-h8": "BiCGStab, half, 8 inputs",
    "bicg-h8-r18": "BiCGStab, half, 8 inputs, full links", "bicg-h4": "BiCGStab, half, 4 inputs",
    "bicg-s16": "BiCGStab, single", "bicg-s8": "BiCGStab, single, 8 inputs",
    "gcr-h16": "GCR, half", "gcr-h16-r18": "GCR, half, full links", "gcr-h8-k24": "GCR, half, 8 inputs, restart 24",
    "gcr-s16": "GCR, single", "mg-base": "Multigrid, default", "mg-w4": "Multigrid, 4 inputs", "mg-w8": "Multigrid, 8 inputs",
    "mg-r18": "Multigrid, full links", "mg-coarse": "Multigrid, coarse MMA", "mg-relaxed": "Multigrid, looser coarse solve",
    "mg-k24": "Multigrid, 4 inputs, restart 24", "mg-k24-w8": "Multigrid, 8 inputs, restart 24",
    "mg-k24-w16": "Multigrid, 16 inputs, restart 24",
}


def name(arm, bold=True):
    if arm.startswith("DUET2"):
        return ("**Duet2** (Bismuth)" if bold else "Duet2 (Bismuth)")
    return NAMES[arm]


def table(head, rows, align=None):
    align = align or ["l"] + ["r"] * (len(head) - 1)
    sep = [":---" if a == "l" else "---:" for a in align]
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in [head, sep] + rows)


seconds, paired, result, tuning, rejected = {}, {}, {}, {}, {}
for s in dict.fromkeys(L):          # the replay prints its first lines once per case; keep each line once
    if m := re.match(r"SECONDS (\w+) (\S+) (\S+) \[(.*?)\] median (\S+) steps (\S+) audit_max_cpu (\S+)", s):
        seconds[m[1], m[2], m[3]] = dict(runs=[float(x) for x in m[4].split(",")], median=float(m[5]), steps=float(m[6]), audit=float(m[7]))
    elif m := re.match(r"PAIRED (\w+) (\S+) (\S+) (\S+) \[(.*?)\] median (\S+)", s):
        paired[m[1], m[2], m[4]] = dict(rounds=[float(x) for x in m[5].split(",")], median=float(m[6]), ours=m[3])
    elif m := re.match(r"RESULT (\w+) (\S+) limiting (\S+) (\S+) worst (\S+) beats_half_time (\w+)", s):
        result[m[1]] = dict(ours=m[2], field=m[3], rival=m[4], worst=float(m[5]), passed=m[6] == "True")
    elif m := re.match(r"TUNING (\w+) (\S+) proxy_s (\S+) steps (\S+) finalist (\w+)", s):
        tuning.setdefault(m[1], []).append((m[2], float(m[3]), float(m[4]), m[5] == "True"))
    elif m := re.match(r"TUNING_REJECTED (\w+) (\S+)", s):
        rejected.setdefault(m[1], []).append(m[2])
assert set(result) == set(CASES) and all(r["passed"] for r in result.values())

spread = 0
for case, label in CASES.items():
    r = result[case]
    fields = list(dict.fromkeys(f for (c, f, _) in seconds if c == case))
    rows = []
    for f in fields:
        arms = sorted((a for (c, g, a) in seconds if c == case and g == f), key=lambda a: seconds[case, f, a]["median"])
        for a in arms:
            s = seconds[case, f, a]
            spread = max(spread, max(s["runs"]) / min(s["runs"]) - 1)
            p = paired.get((case, f, a))
            rows.append([f"`{f}`", name(a), *(f"{x:.2f}" for x in s["runs"]), f"{s['median']:.2f}",
                         f"{p['median']:.4f}" if p else "1", f"{100 * (1 - p['median']):.1f}%" if p else ""])
    V[f"table_final_{case}"] = table(["Field", "Solver", "Run 1 (s)", "Run 2 (s)", "Run 3 (s)", "Median (s)", "Duet2 / this", "Duet2 saves"], rows,
                                     ["l", "l"] + ["r"] * 6)
    V[f"final_worst_{case}"] = f"{r['worst']:.4f}"
    V[f"final_save_{case}"] = f"{100 * (1 - r['worst']):.1f}%"
    V[f"final_speed_{case}"] = f"{1 / r['worst']:.2f}"
    V[f"final_field_{case}"] = r["field"]
    V[f"final_rival_{case}"] = NAMES[r["rival"]]
    ours, rival = seconds[case, r["field"], r["ours"]], seconds[case, r["field"], r["rival"]]
    V[f"final_s_{case}"] = f"{ours['median']:.1f}"
    V[f"final_quda_s_{case}"] = f"{rival['median']:.1f}"
    V[f"final_minutes_{case}"] = f"{48 * ours['median'] / 60:.0f}"
    V[f"final_audit_{case}"] = "%.1f × 10⁻¹¹" % (1e11 * max(s["audit"] for (c, _, a), s in seconds.items() if c == case and a.startswith("DUET")))
    quda_audit = max(s["audit"] for (c, _, a), s in seconds.items() if c == case and not a.startswith("DUET"))
    V[f"final_audit_quda_{case}"] = "%.2f × 10⁻¹⁰" % (1e10 * quda_audit) if quda_audit >= 1e-10 else "%.1f × 10⁻¹¹" % (1e11 * quda_audit)
    # screen
    t = tuning[case]
    quda = [x for x in t if not x[0].startswith("DUET")]
    V[f"final_n_{case}"] = len(quda) + len(rejected.get(case, []))
    best2 = min((x for x in t if x[0].startswith("DUET2")), key=lambda x: x[1])
    old = next(x for x in t if x[0] == "DUET1")
    V[f"final_blocks_{case}"] = best2[0].split("-z")[1]
    V[f"duet12_{case}"] = f"{best2[1] / old[1]:.3f}"
    V[f"duet12_s_{case}"] = f"{old[1]:.1f} → {best2[1]:.1f}"
    V[f"duet12_k_{case}"] = f"{old[2]:.0f} → {best2[2]:.0f}"
    F[f"final_{case}"] = [[a, name(a, False), seconds[case, r["field"], a]["median"]] for (c, f, a) in seconds if c == case and f == r["field"]]
    F[f"final_screen_{case}"] = [[a, name(a, False), s] for a, s, _, _ in sorted(t, key=lambda x: x[1]) if a == best2[0] or not a.startswith("DUET2")]
    F[f"final_field_{case}"] = r["field"]
V["final_spread"] = f"{100 * spread:.2f}%"
V["final_round_gap"] = f"{max(max(p['rounds']) - min(p['rounds']) for p in paired.values()):.4f}"
V["final_pairs"] = len(paired)
V["final_n_duet"] = len([x for x in tuning["em1"] if x[0].startswith("DUET")])
V["final_audits"] = len(seconds)
V["final_audit_solutions"] = f"{800 * len(seconds):,}"

# work per batch of 16: Duet2 against the fastest BiCGStab finalist (an iteration is two applications of K)
rows = []
for case, label in CASES.items():
    fields = list(dict.fromkeys(f for (c, f, _) in seconds if c == case))
    duet = next(a for (c, f, a) in seconds if c == case and a.startswith("DUET"))
    bicg = min((a for (c, f, a) in seconds if c == case and a.startswith("bicg")), key=lambda a: mean(seconds[case, f, a]["median"] for f in fields))
    for a, per in ((duet, 1), (bicg, 2)):
        k = mean(seconds[case, f, a]["steps"] for f in fields) * per
        ms = mean(seconds[case, f, a]["median"] for f in fields) * 1000 / 50
        rows.append([label, name(a), f"{k:.0f}", f"{ms:.0f}", f"{ms / k:.2f}"])
        V[f"work_{'duet' if per == 1 else 'bicg'}_{case}"] = f"{ms / k:.2f}"
    V[f"work_ratio_{case}"] = f"{float(V[f'work_bicg_{case}']) / float(V[f'work_duet_{case}']):.1f}"
V["table_final_work"] = table(["Case", "Solver", "K applications per batch", "ms per batch", "ms per application"], rows, ["l", "l", "r", "r", "r"])

# history table: three more rows
if "GPU278" not in V["table_history"]:
    V["table_history"] = V["table_history"].replace("**", "")
    for case, label in CASES.items():
        r = result[case]
        o, q = seconds[case, r["field"], r["ours"]]["median"], seconds[case, r["field"], r["rival"]]["median"]
        V["table_history"] += "\n| " + " | ".join(f"**{x}**" for x in ["GPU278", label, "Duet2", f"{o:.1f}", NAMES[r["rival"]], f"{q:.1f}", f"{r['worst']:.3f}",
                                                                           f"−{100 * (1 - r['worst']):.1f}%"]) + " |"

# solver test (job 23720926)
S2, S1 = {}, {}
for s in lab.read_text(errors="replace").splitlines():
    if m := re.match(r"STAGE2 (\w+) (\S+) solver_ms (\S+) tile_ms (\S+) steps (\S+) checks (\S+) worst (\S+) projection (\S+) fallbacks (\d+) (clean|NOT CLEAN)", s):
        S2[m[1], m[2]] = dict(solver=float(m[3]), tile=float(m[4]), steps=float(m[5]), checks=float(m[6]), worst=float(m[7]), clean=m[10] == "clean")
    elif m := re.match(r"STAGE1 (\w+) z3 (\S+)\s+ms/K (\S+)", s):
        S1[m[1], m[2]] = float(m[3])
assert all(v["clean"] for v in S2.values()) and len(S2) == 21
ENG = {"duet2": "**Duet2** (raced)", "duet3": "Duet3 (lean arithmetic)", "comet": "Comet (8-bit vectors)",
       "comet+spectrum": "Comet with 8-bit projection"}
rows = []
for case, label in CASES.items():
    base = S2[case, "duet2"]
    for e, n in ENG.items():
        r = S2[case, e]
        rows.append([label, n, f"{r['steps']:.0f}", f"{r['checks']:.0f}", f"{r['solver']:.1f}", f"{r['tile']:.1f}", f"{base['tile'] / r['tile']:.2f}"])
        V[f"lab_{e.replace('+', '_')}_{case}"] = f"{base['tile'] / r['tile']:.2f}"
V["table_lab"] = table(["Case", "Solver", "K per batch", "64-bit checks", "Solver (ms)", "Whole batch (ms)", "Times faster than Duet2"], rows,
                       ["l", "l", "r", "r", "r", "r", "r"])
V["lab_worst"] = "%.1f × 10⁻¹¹" % (1e11 * max(v["worst"] for v in S2.values()))
V["lab_runs"] = len(S2)
F["lab"] = {case: [[e, ENG[e].replace("**", ""), S2[case, e]["tile"]] for e in ENG] for case in CASES}
step = {"Duet (18 Dec.) step": S1["duet", "duet1"], "Duet2 step, as raced": S1["duet", "base"], "Duet2 step with the lean arithmetic": S1["duet", "lean"],
        "Duet2 layout, memory traffic alone": S1["duet", "copy"], "Comet step (8-bit vectors)": S1["comet", "base"], "Comet layout, memory traffic alone": S1["comet", "copy"]}
V["table_step"] = table(["Step, 16 inputs, 48 × 24³", "ms per application of K"], [[k, f"{v:.3f}"] for k, v in step.items()])
V["step_duet2"], V["step_lean"], V["step_comet"] = (f"{S1[k]:.3f}" for k in (("duet", "base"), ("duet", "lean"), ("comet", "base")))
V["step_copy_duet2"], V["step_copy_comet"] = f"{S1['duet', 'copy']:.3f}", f"{S1['comet', 'copy']:.3f}"
V["step_copy_share"] = f"{100 * S1['duet', 'copy'] / S1['duet', 'base']:.0f}%"
V["step_lean_gain"] = f"{100 * (1 - S1['duet', 'lean'] / S1['duet', 'base']):.0f}%"

out.write_text(json.dumps(J, ensure_ascii=False, indent=1))
for k in sorted(V):
    if k.startswith(("final_", "duet12", "work_", "lab_", "step_")):
        print(k, "=", V[k])
