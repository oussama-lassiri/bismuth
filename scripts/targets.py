"""Score the fixed i9 suite using the published, rounded throughput rows."""
import argparse
from decimal import Decimal, InvalidOperation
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


def score(key, ob, bi):
    group, _, ty, count = key
    if count == 8:
        return "control", None
    if count == 24:
        return "T3", bi >= Decimal("1.10") * ob
    if group == "Large (1T)":
        return "T1", bi >= max(Decimal("1.05") * ob, Decimal("0.85") * PEAK[ty])
    return "T2", bi >= 2 * ob


def summarize(rows, emit=print):
    counts = {name: [0, 0] for name in ("T1", "T2", "T3")}
    emit("Three-run medians in GFLOP/s, i9 default 5.7 GHz P-core")
    for key, samples in rows.items():
        group, shape, ty, _ = key
        ob, bi = map(median, zip(*samples))
        name, passed = score(key, ob, bi)
        status = ""
        if passed is not None:
            counts[name][0] += int(passed)
            counts[name][1] += 1
            status = "met" if passed else "missed"
        emit(f"{group:24} {shape:15} {ty} OB {ob:8.2f} BI {bi:8.2f} {100*bi/ob:6.1f}% {name} {status}")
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
