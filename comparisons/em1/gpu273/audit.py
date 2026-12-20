"""Recompute the complete paired local result without a GPU."""

import json
import sys
from pathlib import Path
from statistics import median

from screen import validate
from trials import raw_samples, require

directory = Path(sys.argv[1])
expected = []
times = {}
ids = {}
devices = set()
errors = {"flow": [], "crest": []}
for k in range(3):
    for f, field in enumerate(["0x52660b", "0x52660c"]):
        batch = f"N{f}l{k}"
        pair = {}
        for arm in ["crest", "flow"] if (k + f) % 2 == 0 else ["flow", "crest"]:
            expected.append(f"{batch} {field} {8 * (k + 1)} {arm}")
            row = {"batch": batch, "method": arm, "width": 12}
            path = directory / f"{batch}-{arm}-12.log"
            require(
                any(
                    s.startswith("LOADED ") and s.endswith(f"/bin/{arm}/lib269_clean.so")
                    for s in path.read_text().splitlines()
                ),
                "wrong library",
            )
            samples = raw_samples(directory, row)
            validate(dict(row, method="GPU12", phase="rank"), samples, ids)
            for s in samples:
                devices.add(s["gpu_uuid"])
                errors[arm].extend(s["cpu"])
            score = samples[1]
            first = samples[0]["elapsed_ms"]
            require(samples[0]["delivery_ms"] <= first < float("inf"), "initial clock")
            mv, rst = score["mv"], score["rst"]
            calls = mv if arm == "flow" else 12 * mv + 11 * (rst - 1)
            pair[arm] = {
                "ms": score["delivery_ms"] / 16,
                "first_seconds": first / 1000,
                "K": calls,
                "checks": rst,
                "worst": max(score["cpu"]),
                "hash": score["input"],
            }
        times.setdefault(field, []).append(pair)
require((directory / "order.txt").read_text().splitlines() == expected, "order")
require(len(devices) == 1 and len(ids) == 12, "identity")
ratios = []
for field, pairs in times.items():
    paired = [r["flow"]["ms"] / r["crest"]["ms"] for r in pairs]
    ratios.append(median(paired))
    for arm in errors:
        print(
            field,
            arm,
            "ms/input",
            [round(r[arm]["ms"], 4) for r in pairs],
            "median",
            median(r[arm]["ms"] for r in pairs),
            "first batch s",
            median(r[arm]["first_seconds"] for r in pairs),
            "K",
            [r[arm]["K"] for r in pairs],
        )
    print("paired", paired, "median", median(paired))
for arm, values in errors.items():
    print(arm, "warm + scored checks", len(values), "worst", max(values))
print(
    "worst paired median", max(ratios), "lead", max(ratios) < 1, "ten percent", max(ratios) <= 0.90
)
if len(sys.argv) > 2:
    Path(sys.argv[2]).write_text(json.dumps(times, indent=2, allow_nan=False) + "\n")
