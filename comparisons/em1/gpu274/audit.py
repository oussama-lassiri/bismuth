"""Verify held-out field comparisons from raw records, not summary rows."""

import json
from pathlib import Path
from statistics import median

from screen import validate
from trials import raw_samples, require

ids, gpu, rows, errors, expected = {}, set(), [], [], []
for k in range(3):
    for f in range(2):
        for mass in ["light", "charm"]:
            key = f"H{f}{mass[0]}{k}"
            arms = ["base", "flow", "duet"] if mass == "light" else ["base", "duet"]
            ordered = arms[k % len(arms) :] + arms[: k % len(arms)]
            field = f"0x52662{4 + f}"
            row = {"mass": mass, "batch": key, "field": field}
            for m in ordered[::-1] if f else ordered:
                expected.append(f"{key} {field} {mass} {m}")
                deg = 8 if m == "base" else (12 if mass == "light" else 6)
                suffix = "/bin/" + ("" if m == "base" else m + "/") + "lib269_clean.so"
                lines = Path(f"{key}-{m}-{deg}.log").read_text().splitlines()
                require(
                    any(l.startswith("LOADED ") and l.endswith(suffix) for l in lines), "engine"
                )
                samples = raw_samples(Path("."), {"batch": key, "method": m, "width": deg})
                validate({"batch": key, "method": f"GPU{deg}", "phase": "rank"}, samples, ids)
                for x in samples:
                    errors.extend(x["cpu"])
                    gpu.add(x["gpu_uuid"])
                x = samples[1]
                row[m] = {
                    "ms": x["delivery_ms"] / 16,
                    "inner": x["internal_ms"] / 16,
                    "mv": x["mv"],
                    "rst": x["rst"],
                    "worst": max(x["cpu"]),
                }
            rows.append(row)
require(Path("local.order").read_text().splitlines() == expected, "schedule")
require(len(ids) == 24 and len(errors) == 960 and len(gpu) == 1, "coverage")
print("30 visits, CPU checked", len(errors), "worst", max(errors))
for mass in ["light", "charm"]:
    for field in ["0x526624", "0x526625"]:
        group = [r for r in rows if r["mass"] == mass and r["field"] == field]
        for m in ["base", "flow", "duet"] if mass == "light" else ["base", "duet"]:
            print(
                mass,
                field,
                m,
                "ms/input",
                [round(r[m]["ms"], 4) for r in group],
                "paired DUET/arm",
                median(r["duet"]["ms"] / r[m]["ms"] for r in group),
                "inner ratio",
                median(r["duet"]["inner"] / r[m]["inner"] for r in group),
            )
print(json.dumps(rows, allow_nan=False))
