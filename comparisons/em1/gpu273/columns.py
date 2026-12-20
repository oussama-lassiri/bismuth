"""Recompute 800 column discrepancies independently of the kit's C++ comparator."""

import csv
import math
import sys
from pathlib import Path


def calculate(folder):
    import numpy as np

    shape = (48, 800, 800, 2)
    ref, trial = (folder / f"{arm}.table" for arm in ("crest", "flow"))
    if not all(p.stat().st_size == 491_520_000 for p in (ref, trial)):
        raise ValueError("table size")
    a, b = (np.memmap(p, mode="r", shape=shape, dtype="<f8") for p in (ref, trial))
    sums = np.zeros((2, 800))
    for x, y in zip(a, b):
        sums[0] += np.sum(x * x, axis=(1, 2))
        sums[1] += np.sum((x - y) ** 2, axis=(1, 2))
    with (folder / "columns.csv").open("x", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["column", "crest_squared", "delta_squared"])
        for j in range(800):
            writer.writerow([j, *sums[:, j]])


def replay(folder):
    with (folder / "columns.csv").open() as f:
        rows = list(csv.DictReader(f))
    if [int(r["column"]) for r in rows] != list(range(800)):
        raise ValueError("incomplete columns")
    ratios = []
    for r in rows:
        a, b = float(r["crest_squared"]), float(r["delta_squared"])
        if not (0 < a < math.inf and 0 <= b < math.inf):
            raise ValueError("invalid column")
        ratios.append(math.sqrt(b / a))
    ref = float((folder / "disagreement.txt").read_text())
    worst = max(ratios)
    if not (worst <= 1e-8 and math.isclose(worst, ref, rel_tol=1e-11)):
        raise ValueError((worst, ref))
    print("verified 800 columns; maximum", worst, "at column", ratios.index(worst))


if __name__ == "__main__":
    path = Path(sys.argv[1])
    if sys.argv[2:] == ["compute"]:
        calculate(path)
    replay(path)
