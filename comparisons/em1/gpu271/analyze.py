"""Replay paired Light deliveries. Run next to local logs, trials.py and screen.py."""

import csv
import math
from pathlib import Path
from statistics import median

from screen import validate
from trials import raw_samples, require

arms = ("shift", "edge", "crest")


def read(tag, variant, degree, ids, uuids):
    row = {"batch": tag, "method": variant, "width": degree}
    samples = raw_samples(Path("."), row)
    validate(dict(row, method=f"GPU{degree}", phase="rank"), samples, ids)
    log = Path(f"{tag}-{variant}-{degree}.log").read_text()
    suffix = "/bin/" + ("" if variant == "base" else variant + "/") + "lib269_clean.so"
    require(any(l.startswith("LOADED ") and l.endswith(suffix) for l in log.splitlines()), "binary")
    for s in samples:
        uuids.add(s["gpu_uuid"])
        require(len(uuids) == 1, "device")
        require(
            0 < s["internal_ms"] <= s["delivery_ms"]
            and all(
                0 <= s[x] < math.inf
                for x in ("prep_ms", "cpu_setup_ms", "canonical_alloc_ms", "elapsed_ms")
            ),
            "timers",
        )
    return samples


def summarize():
    rows, ids, uuids = [], {}, set()
    for k in range(3):
        for f in range(2):
            tag = f"Y{f}l{k}"
            for j in range(3):
                arm = arms[(k + (j if not f else 2 - j)) % 3]
                warm, s = read(tag, arm, 12, ids, uuids)
                rows.append(
                    {
                        "tag": tag,
                        "seed": hex(0x526606 + f),
                        "arm": arm,
                        "order": j + 1,
                        "setup": s["setup_ms"],
                        "cpu_setup": s["cpu_setup_ms"],
                        "alloc": s["canonical_alloc_ms"],
                        "prep": s["prep_ms"],
                        "first": warm["elapsed_ms"],
                        "verify": s["verify_ms"],
                        "mv": s["mv"],
                        "checks": s["rst"],
                        "K": 12 * s["mv"] + 11 * (s["rst"] - 1),
                        "internal": s["internal_ms"] / 16,
                        "delivery": s["delivery_ms"] / 16,
                        "cpu_max": max(*s["cpu"], *warm["cpu"]),
                        "peak_kib": s["peak_kib"],
                    }
                )
    require(len(ids) == 12, "distinct batches")
    with open("local.csv", "w", newline="") as file:
        w = csv.DictWriter(file, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("Maximum independent residual", max(r["cpu_max"] for r in rows))
    for arm in arms:
        subset = [r for r in rows if r["arm"] == arm]
        print(arm, {key: round(median(r[key] for r in subset), 5) for key in list(rows[0])[4:-2]})
        for field in ("0", "1", ""):
            rs = [r for r in subset if r["tag"].startswith("Y" + field)]
            base = {r["tag"]: r["delivery"] for r in rows if r["arm"] == "shift"}
            ratios = [r["delivery"] / base[r["tag"]] for r in rs]
            ms = [r["delivery"] for r in rs]
            print(
                field or "overall",
                "ms",
                min(ms),
                median(ms),
                max(ms),
                "ratios",
                min(ratios),
                median(ratios),
                max(ratios),
                "wins",
                sum(x < 1 for x in ratios),
            )
    for tag in ("J0", "C0", "H0"):
        for path in sorted(Path(".").glob(tag + "-*-*.log")):
            _, arm, degree = path.stem.split("-")
            warm, s = read(tag, arm, int(degree), ids, uuids)
            print(tag, arm, degree, s["mv"], s["delivery_ms"] / 16, max(*s["cpu"], *warm["cpu"]))


if __name__ == "__main__":
    summarize()
