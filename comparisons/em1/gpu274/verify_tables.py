"""Re-read resident RTX table bytes before archiving compact logs. No GPU."""
import json
import sys
from pathlib import Path

import numpy as np
from trials import RIVAL, require, sha

mass = sys.argv[1]
folder = Path("local16-" + mass)
refs = {}
rows = (folder / "table-checks.jsonl").read_text().splitlines()
require(len(rows) == 8, "missing trial")
for line in rows:
    row = json.loads(line)
    path = folder / (row["name"] + ".table")
    require(path.stat().st_size == 32 * 800 * 800 * 16 and sha(path) == row["sha"], "bytes")
    values = np.memmap(path, dtype="<c16", mode="r", shape=(32, 800, 800))
    if row["stats"]["audit"]:
        refs[row["name"].split("-")[0]] = values
    require(set(row["diff"]) == set(refs), "bad comparisons")
    for method, ref in refs.items():
        diff = np.zeros(800)
        norm = np.zeros(800)
        for t in range(32):
            norm += np.sum(abs(ref[t]) ** 2, axis=1)
            diff += np.sum(abs(ref[t] - values[t]) ** 2, axis=1)
        require((norm > 0).all(), "zero norm")
        errors = np.sqrt(diff / norm)
        worst = float(errors.max())
        require(worst <= 1e-8, "bad column")
        require(np.isclose(worst, row["diff"][method], rtol=1e-10, atol=1e-25), "C++ mismatch")
        print(mass, row["name"], "vs", method, worst)
require(set(refs) == {"DUET", RIVAL[mass]}, "bad reference set")
