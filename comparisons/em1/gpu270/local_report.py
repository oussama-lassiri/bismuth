"""Recompute the planned three-way local design directly from raw logs."""

import csv
from pathlib import Path
from statistics import median

from screen import validate
from trials import raw_samples, require


def analyze():
    ids, devices, rows = {}, set(), []
    arms = [("base", 8), ("base", 12), ("shift", 12)]
    order = []
    for k in range(3):
        for f in range(2):
            tag = f"H{f}l{k}"
            for i in range(3):
                variant, d = arms[(k + (2 - i if f else i)) % 3]
                arm = ("Poly" if variant == "base" else "Pair") + str(d)
                record = {"batch": tag, "method": variant, "width": d}
                filename = f"{tag}-{variant}-{d}.log"
                order.append(filename)
                expect = "/bin/" + ("shift/" if variant == "shift" else "") + "lib269_clean.so"
                require(
                    any(
                        l.startswith("LOADED ") and l.endswith(expect)
                        for l in Path(filename).read_text().splitlines()
                    ),
                    "wrong variant",
                )
                samples = raw_samples(Path("."), record)
                validate({"batch": tag, "method": "GPU" + str(d), "phase": "rank"}, samples, ids)
                devices.update(s["gpu_uuid"] for s in samples)
                s = samples[1]
                rows.append(
                    {
                        "batch": tag,
                        "seed": f"0x52660{f + 1}",
                        "slice": 7 + 8 * k,
                        "position": i + 1,
                        "arm": arm,
                        "delivery_ms": s["delivery_ms"] / 16,
                        "internal_ms": s["internal_ms"] / 16,
                        "mv": s["mv"],
                        "rst": s["rst"],
                        "hopping_pairs": s["mv"] * d + (s["rst"] - 1) * (d - 1),
                        "max_error": max(max(x["cpu"]) for x in samples),
                    }
                )
    history = [
        l.split()[0] for l in Path("local.log").read_text().splitlines() if l.startswith("H")
    ]
    require(history == [p for p in order for _ in range(2)], "wrong order")
    require(len(devices) == 1 and len(ids) == 12, "device or identities")
    print("verified", len(rows) * 32, "worst", max(r["max_error"] for r in rows))
    for group in ("0x526601", "0x526602", "all"):
        data = [r for r in rows if group == "all" or r["seed"] == group]
        pairs = {}
        for arm in ("Poly8", "Poly12", "Pair12"):
            rr = [r for r in data if r["arm"] == arm]
            pairs[arm] = {r["batch"]: r["delivery_ms"] for r in rr}
            print(
                group,
                arm,
                *(
                    f"{key}={median(r[key] for r in rr):.5f}"
                    for key in ("delivery_ms", "mv", "hopping_pairs")
                ),
            )
        for ref in ("Poly8", "Poly12"):
            ratios = [v / pairs[ref][t] for t, v in pairs["Pair12"].items()]
            print(
                "PAIR12/" + ref, *(round(x, 6) for x in (min(ratios), median(ratios), max(ratios)))
            )
    for tag, mass in (("Xl", "-0.33"), ("Xs", "-0.35"), ("Xc", "+0.15")):
        values = []
        worst = 0
        for variant, d in (("base", 8), ("shift", 12)):
            log = Path(f"{tag}-{variant}-{d}.log")
            suffix = "/bin/" + ("shift/" if variant == "shift" else "") + "lib269_clean.so"
            require(
                any(
                    l.startswith("LOADED ") and l.endswith(suffix)
                    for l in log.read_text().splitlines()
                ),
                "transfer library",
            )
            samples = raw_samples(Path("."), {"batch": tag, "method": variant, "width": d})
            validate({"batch": tag, "method": f"GPU{d}", "phase": "rank"}, samples, ids)
            require(all(s["gpu_uuid"] in devices for s in samples), "device")
            worst = max(worst, max(max(s["cpu"]) for s in samples))
            values.append(samples[1]["delivery_ms"] / 16)
        print("transfer", mass, *values, "ratio", values[1] / values[0], "worst", worst)
    for tag, variant, d in (
        ("Xc", "shift", 6),
        ("Xc", "base", 6),
        ("Xc", "shift", 8),
        ("R0l0", "shift", 8),
        ("R0l0", "shift", 12),
        ("R0l0", "stream", 12),
        ("R0l0", "both", 12),
    ):
        samples = raw_samples(Path("."), {"batch": tag, "method": variant, "width": d})
        validate({"batch": tag, "method": f"GPU{d}", "phase": "rank"}, samples, ids)
        print("exploratory", tag, variant, d, samples[1]["delivery_ms"] / 16)
    return rows


if __name__ == "__main__":
    rows = analyze()
    with Path("local.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
