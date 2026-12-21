"""Add the combined-step job (23722526, 20 December 2026) to numbers.json.

usage: extract_combo.py COMBOLAB_JOB.log NUMBERS.json
Only keys that start with `combo_` or `table_combo` are written. Every comparison is inside this one job:
its own Duet2 and Comet runs are the references, not those of job 23720926.
"""
import json, re, sys
from pathlib import Path

lab, out = map(Path, sys.argv[1:3])
J = json.loads(out.read_text())
V = J["V"]
before = {k: v for k, v in V.items() if not k.startswith(("combo_", "table_combo"))}

CASES = {"em1": "Em1-like", "light": "Light", "charm": "Charm"}
ENG = {"duet2": "**Duet2** (raced)", "comet": "Comet (8-bit vectors)", "combined": "Comet with the combined step"}


def table(head, rows, align):
    sep = [":---" if a == "l" else "---:" for a in align]
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in [head, sep] + rows)


S2, S1 = {}, {}
for s in lab.read_text(errors="replace").splitlines():
    if m := re.match(r"STAGE2 (\w+) (\S+) solver_ms (\S+) tile_ms (\S+) steps (\S+) checks (\S+) worst (\S+) projection (\S+) fallbacks (\d+) (clean|NOT CLEAN)", s):
        S2[m[1], m[2]] = dict(solver=float(m[3]), tile=float(m[4]), steps=float(m[5]), checks=float(m[6]), worst=float(m[7]), clean=m[10] == "clean")
    elif m := re.match(r"STAGE1 (\w+) z3 (\S+)\s+ms/K (\S+)", s):
        S1[m[1], m[2]] = float(m[3])
assert len(S2) == 18 and all(v["clean"] for v in S2.values())

rows = []
for case, label in CASES.items():
    base, comet = S2[case, "duet2"], S2[case, "comet"]
    for e, n in ENG.items():
        r = S2[case, e]
        rows.append([label, n, f"{r['steps']:.0f}", f"{r['checks']:.0f}", f"{r['solver']:.1f}", f"{r['tile']:.1f}",
                     "" if e == "duet2" else f"{base['tile'] / r['tile']:.2f}", f"{100 * (1 - r['tile'] / comet['tile']):.1f}%" if e == "combined" else ""])
    V[f"combo_tile_{case}"] = f"{base['tile'] / S2[case, 'combined']['tile']:.2f}"
    V[f"combo_comet_{case}"] = f"{base['tile'] / comet['tile']:.2f}"
    V[f"combo_less_{case}"] = f"{100 * (1 - S2[case, 'combined']['tile'] / comet['tile']):.1f}%"
    V[f"combo_ms_{case}"] = f"{S2[case, 'combined']['tile']:.0f}"
V["table_combo"] = table(["Case", "Solver", "K per batch", "64-bit checks", "Solver (ms)", "Whole batch (ms)", "Times faster than Duet2", "Less time than Comet"],
                         rows, ["l", "l", "r", "r", "r", "r", "r", "r"])
V["combo_runs"] = len(S2)
V["combo_worst"] = "%.1f × 10⁻¹¹" % (1e11 * max(v["worst"] for v in S2.values()))
gains = [float(V[f"combo_tile_{c}"]) for c in CASES]
V["combo_gain_low"], V["combo_gain_high"] = f"{100 * (min(gains) - 1):.0f}%", f"{100 * (max(gains) - 1):.0f}%"

d, lean, c, l8, dcopy, ccopy = (S1[k] for k in (("duet", "base"), ("duet", "lean"), ("comet", "base"), ("comet", "lean8"), ("duet", "copy"), ("comet", "copy")))
V["table_combo_step"] = table(
    ["Step, 16 inputs, 48 × 24³", "ms per application of K", "Of which above the memory traffic"],
    [["Duet2 step, as raced", f"{d:.3f}", f"{d - dcopy:.3f}"], ["Duet2 step with the lean arithmetic", f"{lean:.3f}", f"{lean - dcopy:.3f}"],
     ["Comet step (8-bit vectors)", f"{c:.3f}", f"{c - ccopy:.3f}"], ["Combined step", f"{l8:.3f}", f"{l8 - ccopy:.3f}"]], ["l", "r", "r"])
V["combo_step"], V["combo_step_comet"] = f"{l8:.2f}", f"{c:.2f}"
V["combo_step_less"] = f"{100 * (1 - l8 / c):.1f}%"
V["combo_save_duet"], V["combo_save_comet"] = f"{d - lean:.2f}", f"{c - l8:.2f}"
V["combo_step_duet2"] = f"{d / l8:.2f}"

assert before == {k: v for k, v in V.items() if not k.startswith(("combo_", "table_combo"))}
out.write_text(json.dumps(J, ensure_ascii=False, indent=1))
for k in sorted(V):
    if k.startswith(("combo_", "table_combo")):
        print(k, "=", V[k])
