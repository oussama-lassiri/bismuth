"""Audit the non-timed 48x24^3 workflow from its log and table comparison."""

import json
import sys
from pathlib import Path
from statistics import median

from trials import records, require


def inspect(lines, arm):
    require(
        any(s.startswith("LOADED ") and s.endswith(f"/bin/{arm}/lib269_clean.so") for s in lines),
        "engine",
    )
    tiles = records(lines, "TILE ")
    checks = [
        json.loads(line.split("errors=")[1])
        for line in lines
        if line.startswith("VERIFY workers=16 ")
    ]
    require([t["k"] for t in tiles] == list(range(50)) and len(checks) == 50, "missing tile")
    require(
        all(
            t["rc"] == t["switches"] == t["folded"] == 0
            and t["degree"] == 12
            and t["mv"] > 0
            and t["rst"] > 0
            and 0 <= t["worst"] <= 1e-10
            for t in tiles
        ),
        "tile rejected",
    )
    require(all(len(c) == 16 and all(0 <= x <= 1e-10 for x in c) for c in checks), "CPU residual")
    prefix = "STREAM columns=800 worst_projection="
    require(lines[-1].startswith(prefix), "interrupted")
    projection = float(lines[-1][len(prefix) :])
    require(0 <= projection <= 1e-10, "projection")
    work = [t["mv"] if arm == "flow" else 12 * t["mv"] + 11 * (t["rst"] - 1) for t in tiles]
    return {
        "arm": arm,
        "columns": sum(map(len, checks)),
        "max_cpu": max(map(max, checks)),
        "max_projection": projection,
        "min_median_max_K": [min(work), median(work), max(work)],
    }


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    for arm in ("flow", "crest"):
        lines = (folder / f"{arm}.log").read_text().splitlines()
        print(inspect(lines, arm))
    diff = float((folder / "disagreement.txt").read_text())
    require(0 <= diff <= 1e-8, "table disagreement")
    print("worst relative column difference", diff)
