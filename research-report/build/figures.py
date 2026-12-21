"""Draw the four report figures from numbers.json (static, light surface)."""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

root = Path(sys.argv[1]); F = json.loads((root / "build/numbers.json").read_text())["F"]
INK, SUB, GRID, GRAY = "#191919", "#666666", "#e4e4e4", "#b9bdc3"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": SUB, "xtick.color": SUB,
                     "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})


def base(ax, xmax, xlabel):
    ax.set_xlim(0, xmax); ax.set_xlabel(xlabel); ax.tick_params(length=0)
    ax.xaxis.grid(True, color=GRID, lw=.8); ax.set_axisbelow(True); ax.invert_yaxis()


def save(fig, name):
    for ext in ("svg", "png"):
        fig.savefig(root / f"figures/{name}.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


plain = lambda s: s.replace("**", "").replace(" (Bismuth)", "")

# Figure 1: final race (GPU278), the unseen field that sets the score in each case
CASES = (("em1", "Em1-like"), ("light", "Light"), ("charm", "Charm"))
fig, axes = plt.subplots(3, 1, figsize=(6.3, 5.5), gridspec_kw=dict(hspace=.95, height_ratios=[5, 6, 5]))
for ax, (case, label) in zip(axes, CASES):
    rows = sorted(F[f"final_{case}"], key=lambda r: r[2])
    top = rows[-1][2] * 1.12
    for y, (arm, name, v) in enumerate(rows):
        ours = arm.startswith("DUET")
        ax.barh(y, v, .58, color=BLUE if ours else GRAY)
        ax.text(v + top * .012, y, f"{v:.1f}", va="center", fontsize=9, fontweight="bold" if ours else "normal")
    ax.set_yticks(range(len(rows)), [r[1] for r in rows])
    half = rows[1][2] / 2
    ax.axvline(half, color=SUB, lw=1.5, ls=(0, (4, 2.7)))
    base(ax, top, "seconds per 800-input report" if case == "charm" else "")
    ax.text(half, 1.02, f"half of fastest QUDA: {half:.1f} s", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, color=SUB)
    ax.set_title(f"{label}, field {F[f'final_field_{case}']}", loc="left", fontsize=10.5, fontweight="bold", pad=16, x=-.42)
save(fig, "fig1-final")

# Figure 2: solver lineage, host delivery on the A100
rows = F["lineage"]; mg = rows[-1][1]; rows = rows[:-1]
fig, ax = plt.subplots(figsize=(6.2, 1.9))
for y, (name, v) in enumerate(rows):
    ax.barh(y, v, .56, color=BLUE); ax.text(v + 2, y, f"{v:.0f}", va="center")
ax.set_yticks(range(len(rows)), [r[0] for r in rows])
ax.axvline(mg, color=SUB, lw=1.5, ls=(0, (4, 2.7)))
base(ax, 200, "milliseconds per input, Light, host memory to host memory (mean of per-field medians)")
ax.text(mg, 1.01, f"QUDA default multigrid, 16 inputs: {mg:.0f}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, color=SUB)
save(fig, "fig2-lineage")

# Figure 3: all settings screened for the Em1-like case in the final race
fam = lambda a: ("Bismuth", BLUE) if a.startswith("DUET") else ("QUDA BiCGStab", ORANGE) if a.startswith("bicg") else ("QUDA GCR", AQUA) if a.startswith("gcr") else ("QUDA multigrid", YELLOW)
rows = F["final_screen_em1"]; top = 115
fig, ax = plt.subplots(figsize=(6.3, 5.3))
for y, (arm, name, v) in enumerate(rows):
    ax.barh(y, v, .62, color=fam(arm)[1])
best = next(i for i, r in enumerate(rows) if fam(r[0])[0] != "Bismuth")
for i in (0, 1, best):
    ax.text(rows[i][2] + top * .012, i, f"{rows[i][2]:.1f}", va="center", fontsize=8.5)
ax.set_yticks(range(len(rows)), [r[1] for r in rows], fontsize=8)
base(ax, top, "screening time, scaled to one 800-input report (s)")
ax.set_ylim(len(rows) - .4, -.6)
fig.legend(handles=[Patch(color=c, label=l) for l, c in (("Bismuth", BLUE), ("QUDA BiCGStab", ORANGE), ("QUDA GCR", AQUA), ("QUDA multigrid", YELLOW))],
           loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(.42, .96), fontsize=9, handlelength=1, handleheight=1)
save(fig, "fig3-screen-em1")

# Figure 4: solver test after the race (job 23720926), one batch of 16 inputs
fig, axes = plt.subplots(1, 3, figsize=(7.4, 1.75), gridspec_kw=dict(wspace=.12))
for i, (ax, (case, label)) in enumerate(zip(axes, CASES)):
    rows = F["lab"][case]; ref = rows[0][2]; top = max(r[2] for r in rows) * 1.14
    for y, (eng, name, v) in enumerate(rows):
        ax.barh(y, v, .58, color=BLUE if eng == "duet2" else GRAY)
        out = v > ref * 1.02            # a bar past the reference line carries its label outside, clear of the line
        ax.text(v + top * .02 if out else v - top * .02, y, f"{v:.0f}", va="center", ha="left" if out else "right", fontsize=8.5,
                color="white" if eng == "duet2" else INK, fontweight="bold" if eng == "duet2" else "normal")
    ax.axvline(ref, color=SUB, lw=1.2, ls=(0, (4, 2.7)))
    ax.set_yticks(range(len(rows)), [r[1] for r in rows] if i == 0 else [""] * len(rows))
    base(ax, top, "ms per batch of 16" if i == 1 else "")
    ax.set_title(label, loc="left", fontsize=10.5, fontweight="bold")
save(fig, "fig4-solver-test")
