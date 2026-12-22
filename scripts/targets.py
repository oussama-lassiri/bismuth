"""Score three runs of the fixed i9 suite against the targets in SPEC.md section 5."""
import argparse
from decimal import Decimal, InvalidOperation
from math import prod
from pathlib import Path
from statistics import median

GROUPS = {
    ("Small (1T)", 1): ["16x16x16", "32x32x32", "64x64x64"],
    ("Skinny (1T)", 1): ["4096x16x64", "16x4096x64", "1024x32x1024"],
    ("Large (1T)", 1): ["512x512x512", "1024x1024x1024", "2048x2048x2048"],
    ("Large (24 cores, 8P+16E)", 24): ["1024x1024x1024", "2048x2048x2048"],
    ("Large (8 P-cores)", 8): ["1024x1024x1024", "2048x2048x2048"],
}
PEAK = {"f64": Decimal("91.2"), "f32": Decimal("182.4")}


def load(directory):
    rows = {(g, s, t, n): [] for (g, n), sizes in GROUPS.items()
            for s in sizes for t in PEAK}
    for run in (1, 2, 3):
        for line in (directory / f"{run}.log").read_text().splitlines():
            if not line.startswith(("| Small ", "| Skinny ", "| Large ")):
                continue
            try:
                group, shape, ty, count, ob, bi, *_ = map(str.strip, line.strip("|").split("|"))
                key = group, shape.replace("×", "x"), ty, int(count)
                pair = Decimal(ob), Decimal(bi)
                if len(rows[key]) != run - 1 or not all(x.is_finite() and x > 0 for x in pair):
                    raise ValueError
            except (KeyError, ValueError, InvalidOperation) as exc:
                raise ValueError(f"Invalid or duplicate sample in run {run}: {line}") from exc
            rows[key].append(pair)
        missing = [k for k, v in rows.items() if len(v) != run]
        if missing:
            raise ValueError(f"Missing data in run {run}: {missing}")
    return rows


def required(key, medians):
    """The target a row belongs to and the GFLOP/s it needs, or None for a control row."""
    group, shape, ty, count = key
    ob, _ = medians[key]
    if count == 8:
        return "control", None
    if count == 24 and shape == "2048x2048x2048":
        # OpenBLAS can be faster on the 8 P-cores alone, so Bismuth must beat its better result.
        return "T3", Decimal("1.30") * max(ob, medians["Large (8 P-cores)", shape, ty, 8][0])
    if count == 24:
        return "T3", Decimal("1.10") * ob
    if group == "Large (1T)":
        lead = Decimal("1.05") if ty == "f64" else 1
        return "T1", max(lead * ob, Decimal("0.85") * PEAK[ty])
    return "T2", Decimal("1.05") * ob


def summarize(rows, emit=print):
    counts = {name: [0, 0] for name in ("T1", "T2", "T2 mean", "T3")}
    medians = {key: tuple(map(median, zip(*samples))) for key, samples in rows.items()}
    ratios = []
    emit("Three-run medians in GFLOP/s, i9 default 5.7 GHz P-core")
    for key, (ob, bi) in medians.items():
        group, shape, ty, _ = key
        name, need = required(key, medians)
        status = ""
        if need is not None:
            counts[name][0] += int(bi >= need)
            counts[name][1] += 1
            status = f" needs {need:8.2f} " + ("met" if bi >= need else "missed")
        if name == "T2":
            ratios.append(bi / ob)
        emit(f"{group:24} {shape:15} {ty} OB {ob:8.2f} BI {bi:8.2f} {100*bi/ob:6.1f}% {name}{status}")
    mean = prod(ratios) ** (Decimal(1) / len(ratios))
    counts["T2 mean"] = [int(mean >= Decimal("1.20")), 1]
    emit(f"T2 geometric mean {100*mean:.1f}% needs 120.0% " + ("met" if counts["T2 mean"][0] else "missed"))
    emit("SPEC targets    " + "    ".join(f"{k} {a}/{b}" for k, (a, b) in counts.items()))
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory with 1.log, 2.log, 3.log")
    parser.add_argument("--require-targets", action="store_true")
    args = parser.parse_args()
    try:
        results = summarize(load(args.directory))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.require_targets and any(a != b for a, b in results.values()):
        raise SystemExit("SPEC targets missed")
