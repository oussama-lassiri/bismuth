"""Read the raw cluster records and emit every table and number used in the report.

usage: extract.py EVIDENCE_DIR PERSISTENT_DIR REPO_DIR OUT.json
EVIDENCE_DIR holds the four extracted archives (gpu276-plus, gpu274, charm16, gpu273-r1).
"""
import csv, json, re, sys
from pathlib import Path
from statistics import median

ev, persist, repo, out = map(Path, sys.argv[1:5])
V = {}          # scalars and markdown tables, keyed by placeholder name
F = {}          # figure data


def lines(path, tag):
    return [json.loads(l[len(tag):]) for l in path.read_text(errors="replace").splitlines() if l.startswith(tag + "{")]


def table(head, rows, align=None):
    align = align or ["l"] + ["r"] * (len(head) - 1)
    sep = [":---" if a == "l" else "---:" for a in align]
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in [head, sep] + rows)


def pct(r):                     # ratio -> "46.3%" less time
    return f"{100 * (1 - r):.1f}%"


NAMES = {
    "DUET": "**Duet** (Bismuth)", "REPLAY": "Replay (Bismuth)", "GPU8": "Poly8 (Bismuth)",
    "bicg-h16": "BiCGStab, half", "bicg-h16-r18": "BiCGStab, half, full links", "bicg-h16-r8": "BiCGStab, half, 8-number links",
    "bicg-h8": "BiCGStab, half, 8 inputs", "bicg-h4": "BiCGStab, half, 4 inputs",
    "bicg-s16": "BiCGStab, single", "bicg-s8": "BiCGStab, single, 8 inputs", "bicg-s4": "BiCGStab, single, 4 inputs",
    "gcr-h16": "GCR, half", "gcr-h16-r18": "GCR, half, full links", "gcr-h16-r8": "GCR, half, 8-number links",
    "gcr-h8": "GCR, half, 8 inputs", "gcr-h8-k24": "GCR, half, 8 inputs, restart 24", "gcr-h4": "GCR, half, 4 inputs",
    "gcr-s16": "GCR, single", "gcr-s8": "GCR, single, 8 inputs", "gcr-s4": "GCR, single, 4 inputs",
    "mg-base": "Multigrid, default", "mg-k24": "Multigrid, 4 inputs, restart 24, post-smoothing 8",
    "mg-relaxed": "Multigrid, looser coarse solve", "mg-coarse": "Multigrid, coarse MMA", "mg-mma": "Multigrid, coarse + transfer MMA",
    "mg-packed": "Multigrid, all MMA paths", "mg-r18": "Multigrid, full links", "mg-r8": "Multigrid, 8-number links",
    "mg-w8": "Multigrid, 8 inputs", "mg-w4": "Multigrid, 4 inputs", "mg-32": "Multigrid, 32 vectors, 8 inputs",
    "mg-fast": "Multigrid, 32 vectors, loose, MMA", "mg-fp32": "Multigrid, single preconditioner",
    "mg-fp32-mma": "Multigrid, single preconditioner, MMA", "mg-three": "Multigrid, three levels",
    "mg-three-mma": "Multigrid, three levels, MMA",
}

# ---------------------------------------------------------------- GPU276: the held-out comparison
g = ev / "gpu276-plus"
all_arms = {}
heldrows, worst, cpu_max, spread_max, checks = {}, {}, 0, 0, 0
for mass in ("light", "charm"):
    fz = json.loads((g / f"a100-{mass}-0" / "frozen.json").read_text())
    px = {k: v / 1000 for k, v in fz["proxy_ms"].items()}
    rivals = [k for k in px if k not in ("DUET", "GPU8", "REPLAY")]
    all_arms[mass] = rivals
    V[f"n_{mass}"] = len(rivals)
    F[f"screen_{mass}"] = sorted(([k, NAMES[k], px[k]] for k in px), key=lambda r: r[2])
    rows, w = [], (0, None, None)
    for job, seed in ((1, "0x527611"), (2, "0x527612")):
        d = g / f"a100-{mass}-{job}"
        t = {}
        for f in sorted(d.glob("measure-*.json")):
            r = json.loads(f.read_text())
            t.setdefault(r["arm"], {})[r["round"]] = r["stats"]["ms"] / 1000
        for f in sorted(d.glob("audit-*.json")):
            cpu_max = max(cpu_max, json.loads(f.read_text())["stats"]["max_cpu"]); checks += 800
        for arm in fz["selected"]:
            v = [t[arm][k] for k in (0, 1, 2)]
            spread_max = max(spread_max, (max(v) - min(v)) / median(v))
            ratio = median(t["DUET"][k] / t[arm][k] for k in (0, 1, 2))
            F.setdefault(f"held_{mass}", {}).setdefault(seed, []).append([arm, NAMES[arm], median(v)])
            rows.append([seed, NAMES[arm], *(f"{x:.2f}" for x in v), f"{median(v):.2f}", "1" if arm == "DUET" else f"{ratio:.4f}", "" if arm == "DUET" else pct(ratio)])
            if arm != "DUET" and ratio > w[0]:
                w = (ratio, arm, seed)
    V[f"table_held_{mass}"] = table(["Field", "Solver", "Run 1 (s)", "Run 2 (s)", "Run 3 (s)", "Median (s)", "Duet / this", "Duet saves"], rows, ["l", "l"] + ["r"] * 6)
    worst[mass] = w
    V[f"worst_{mass}"] = f"{w[0]:.4f}"; V[f"save_{mass}"] = pct(w[0]); V[f"cut_{mass}"] = f"{100 * (1 - 0.5 / w[0]):.1f}%"
    V[f"speed_{mass}"] = f"{1 / w[0]:.2f}"
V["distinct"] = len(set(all_arms["light"]) | set(all_arms["charm"]))
V["n_total"] = V["n_light"] + V["n_charm"]
V["cpu_max"] = f"{cpu_max:.2e}".replace("e-11", " × 10⁻¹¹"); V["cpu_checks"] = f"{checks:,}"
V["spread_max"] = f"{100 * spread_max:.2f}%"

# work per batch and where the time goes
rows, duet_res, quda_res = [], 0, 0
for mass, rival in (("light", "bicg-h16"), ("charm", "bicg-h16-r18")):
    for arm in ("DUET", rival):
        s, k, inner = [], [], []
        for job in (1, 2):
            for rnd in (0, 1, 2):
                f = g / f"a100-{mass}-{job}" / f"measure-{rnd}-{arm}.log"
                T = lines(f, "TILE "); s.append(lines(f, "SLICE ")[0]["ms"] / 1000)
                assert len(T) == 50
                if arm == "DUET":
                    k.append(sum(t["mv"] for t in T) / 50); inner.append(sum(t["internal_ms"] for t in T) / 1000)
                    duet_res = max(duet_res, max(t["worst"] for t in T))
                    assert not any(t["rc"] or t["switches"] or t["folded"] for t in T)
                else:
                    k.append(2 * sum(sum(t["iter"]) for t in T) / 50)
                    quda_res = max(quda_res, max(x for t in T for x in t["true_res"]))
        S, K = median(s), median(k)
        V[f"k_{mass}_{'duet' if arm == 'DUET' else 'quda'}"] = f"{K:.0f}"
        V[f"msk_{mass}_{'duet' if arm == 'DUET' else 'quda'}"] = f"{1000 * S / 50 / K:.2f}"
        if arm == "DUET":
            base = 1000 * S / 50 / K
            V[f"inner_{mass}"] = f"{median(inner):.2f}"; V[f"outer_{mass}"] = f"{median(a - b for a, b in zip(s, inner)):.2f}"; V[f"total_{mass}"] = f"{S:.2f}"
        else:
            V[f"perstep_{mass}"] = f"{(1000 * S / 50 / K) / base:.1f}"
        rows.append([mass.capitalize(), NAMES[arm], f"{K:.0f}", f"{1000 * S / 50:.0f}", f"{1000 * S / 50 / K:.2f}"])
V["table_work"] = table(["Mass", "Solver", "K applications per batch", "ms per batch", "ms per application"], rows, ["l", "l", "r", "r", "r"])
V["duet_res"] = f"{duet_res:.2e}".replace("e-11", " × 10⁻¹¹"); V["quda_res"] = f"{quda_res * 1e11:.3f} × 10⁻¹¹"
V["overshoot"] = f"{1e-10 / duet_res:.1f}"

# replay ablation
abl = {}
for l in (persist / "gpu276/a100-results/gpu276-plus-collect.txt").read_text(errors="replace").splitlines():
    m = re.match(r"ABLATION (light|charm) (\S+) lanes .* train_ms ([\d.]+) transfer_K (\d+) refresh (\d+) .* transfer_api/Duet ([\d.]+) le90 (\w+)", l)
    if m:
        abl.setdefault(m[1], {})[m[2]] = dict(train=float(m[3]), K=int(m[4]), refresh=int(m[5]), api=float(m[6]), ok=m[7])
assert all(len(v) == 17 for v in abl.values()) and not any(a["ok"] == "True" for v in abl.values() for a in v.values())
rows = []
for tag, label in (("norm/auto", "Original rule: teach on the largest input"), ("LapH0/auto", "Teach on the lowest Laplacian mode"), ("random0/auto", "Teach on a random input"),
                   ("random0/80", "Random input, long stretches between checks"), ("LapH0/20", "Lowest mode, frequent checks"), ("GMRES-LapH0/40", "GMRES teacher on the lowest mode")):
    a, b = abl["light"][tag], abl["charm"][tag]
    rows.append([label, f"{a['train'] / 1000:.2f}", a["K"], f"{a['api']:.3f}", f"{b['train'] / 1000:.2f}", b["K"], f"{b['api']:.3f}"])
V["table_replay"] = table(["Teacher", "Light: learning (s)", "Light: K", "Light: time / Duet", "Charm: learning (s)", "Charm: K", "Charm: time / Duet"], rows)
V["replay_best_light"] = f"{min(a['api'] for a in abl['light'].values()):.3f}"; V["replay_best_charm"] = f"{min(a['api'] for a in abl['charm'].values()):.3f}"

# ---------------------------------------------------------------- GPU273/GPU274: host delivery on the A100
def rank(d):
    T, n, w = {}, 0, 0
    for r in map(json.loads, (d / "order.jsonl").open()):
        if r.get("phase") == "prime":
            continue
        s = lines(d / "{batch}-{method}-{width}.log".format(**r), "DELIVERY ")
        assert len(s) == 2
        n += sum(len(x["cpu"]) for x in s); w = max(w, max(max(x["cpu"]) for x in s))
        T.setdefault(r["field"], {}).setdefault(f"{r['method']}/{r['width']}", {})[r["t"]] = s[1]["delivery_ms"] / 16
    return T, n, w
L, nl, wl = rank(ev / "gpu274/rank-light"); C, nc, wc = rank(ev / "gpu274/rank-charm"); Fl, nf, wf = rank(ev / "gpu273-r1/rank")
V["rank_checks"] = f"{nl + nc + nf:,}"; V["rank_worst"] = f"{max(wl, wc, wf):.2e}".replace("e-11", " × 10⁻¹¹")
med = lambda T, m: " / ".join(f"{median(T[f][m].values()):.1f}" for f in T)
par = lambda T, a, b: " / ".join(f"{median(T[f][a][t] / T[f][b][t] for t in T[f][a]):.3f}" for f in T)
V["table_lineage_a100"] = table(
    ["Solver", "Experiment", "ms per input, by field", "Ratio to QUDA multigrid/16, same job"],
    [["Poly8", "GPU274", med(L, "GPU8/16"), par(L, "GPU8/16", "MG/16")],
     ["Crest12", "GPU273", med(Fl, "CREST12/16"), par(Fl, "CREST12/16", "MG/16")],
     ["Flow", "GPU273", med(Fl, "FLOW/16"), par(Fl, "FLOW/16", "MG/16")],
     ["Flow", "GPU274", med(L, "FLOW/16"), par(L, "FLOW/16", "MG/16")],
     ["**Duet**", "GPU274", med(L, "DUET/16"), par(L, "DUET/16", "MG/16")],
     ["QUDA multigrid, 16 inputs", "GPU273", med(Fl, "MG/16"), "1"],
     ["QUDA multigrid, 16 inputs", "GPU274", med(L, "MG/16"), "1"]], ["l", "l", "r", "r"])
V["duet_flow"] = par(L, "DUET/16", "FLOW/16")
V["charm_delivery"] = med(C, "DUET/16"); V["charm_delivery_bicg"] = med(C, "BiCGStab/16"); V["charm_delivery_ratio"] = par(C, "DUET/16", "BiCGStab/16")
pair = lambda T, m: sum(median(T[f][m].values()) for f in T) / len(T)
F["lineage"] = [["Poly8", pair(L, "GPU8/16")], ["Crest12", pair(Fl, "CREST12/16")], ["Flow", (pair(Fl, "FLOW/16") + pair(L, "FLOW/16")) / 2], ["Duet", pair(L, "DUET/16")],
                ["QUDA multigrid, 16 inputs", (pair(Fl, "MG/16") + pair(L, "MG/16")) / 2]]

# ---------------------------------------------------------------- resident slices across experiments
def slices(d, arms, rounds):
    return {a: [lines(d / f"{a}-{k}.log", "SLICE ")[0]["ms"] / 1000 for k in range(rounds)] for a in arms}
hist = []
audit = [r for r in csv.DictReader((persist / "gpu269/audit-23661409/slices.csv").open()) if r["audit"] == "False"]
def g269(mass, a, b):
    x = {m: [float(r["elapsed_s"]) for r in audit if r["mass"] == mass and r["method"] == m] for m in (a, b)}
    return x[a], x[b]
def add(exp, mass, bname, rname, b, r):
    q = median(x / y for x, y in zip(b, r))
    hist.append([exp, mass, bname, f"{median(b):.1f}", rname, f"{median(r):.1f}", f"{q:.3f}", f"{100 * (q - 1):+.1f}%".replace("-", "−")])
add("GPU269", "Light", "Poly8", "Multigrid, default", *g269("light", "GPU8", "MG"))
add("GPU269", "Charm", "Poly8", "BiCGStab, single", *g269("charm", "GPU8", "BiCGStab"))
s = slices(ev / "gpu273-r1/slice-light", ("FLOW", "MG"), 3); add("GPU273", "Light", "Flow", "Multigrid, default", s["FLOW"], s["MG"])
s = slices(ev / "gpu274/slice-light", ("DUET", "MG"), 3); add("GPU274", "Light", "Duet", "Multigrid, default", s["DUET"], s["MG"])
s = slices(ev / "gpu274/slice-charm", ("DUET", "BiCGStab"), 3); add("GPU274", "Charm", "Duet", "BiCGStab, single", s["DUET"], s["BiCGStab"])
s = slices(ev / "charm16/check", ("DUET", "GPU8", "HALF", "SINGLE"), 4)
add("Charm16", "Charm", "Poly8", "BiCGStab, half", s["GPU8"], s["HALF"]); add("Charm16", "Charm", "Duet", "BiCGStab, half", s["DUET"], s["HALF"])
V["half_vs_single"] = pct(median(a / b for a, b in zip(s["HALF"], s["SINGLE"])))
for mass in ("light", "charm"):
    w = worst[mass]; h = {r[0]: r[2] for r in F[f"held_{mass}"][w[2]]}
    hist.append(["**GPU276**", f"**{mass.capitalize()}**", "**Duet**", f"**{h['DUET']:.1f}**", f"**{NAMES[w[1]]}**", f"**{h[w[1]]:.1f}**", f"**{w[0]:.3f}**", f"**{100 * (w[0] - 1):+.1f}%**".replace("-", "−")])
V["table_history"] = table(["Experiment", "Mass", "Bismuth solver", "Time (s)", "QUDA setting", "Time (s)", "Ratio", "Time change"], hist, ["l", "l", "l", "r", "l", "r", "r", "r"])

# ---------------------------------------------------------------- CPU264 on PLEIADES
rows = []
label = dict(fused="Shared solver, folded neighbour updates", wide="Shared solver, four stored corrections", schur2="Two-level solver, new map solve", grid12="Two-level solver, old map solve", deflated="**openQCD 2.4.3, deflated**")
for r in csv.DictReader((repo / "comparisons/em1/light-20261217/CPU264-pleiades.csv").open()):
    if r["method"] in label and r["job"] in ("23657209", "23657210") and not (r["job"] == "23657209" and r["method"] in ("wide", "grid12")):
        rows.append([r["node"], label[r["method"]], f"{float(r['total_median_s']):.2f}", f"{float(r['after_s_per_input']):.3f}", f"{float(r['paired_total']):.3f}", f"{float(r['paired_after']):.3f}"])
V["table_cpu"] = table(["Node", "Method", "32 inputs incl. setup (s)", "After setup (s per input)", "Ratio, total", "Ratio, after setup"], rows, ["l", "l", "r", "r", "r", "r"])

# ---------------------------------------------------------------- derived physics constants
g0 = 6 / 5.3
V["em1_csw"] = f"{(1 - .454 * g0 - .175 * g0**2 + .012 * g0**3 + .045 * g0**4) / (1 - .72 * g0):.4f}"
V["em1_m0"] = f"{1 / (2 * .1327) - 4:.4f}".replace("-", "−")
med_h = lambda mass: median(r[2] for s in F[f"held_{mass}"].values() for r in s if r[0] == "DUET")
V["config_light"] = f"{48 * med_h('light') / 60:.0f}"; V["config_charm"] = f"{48 * med_h('charm') / 60:.0f}"
out.write_text(json.dumps(dict(V=V, F=F), ensure_ascii=False, indent=1))
for k, v in V.items():
    print(f"--- {k}\n{v}" if "\n" in str(v) else f"{k} = {v}")
