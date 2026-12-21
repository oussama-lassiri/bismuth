"""Recompute the archived stop decision, not a way to score a failed candidate."""

import json
import math
import sys
from pathlib import Path
from statistics import median

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
from screen import validate
from trials import raw_samples, require


def fields(line):
    return {k: float(v) for k, v in (s.split("=") for s in line.split() if "=" in s)}


def shad(folder, n, rank, precision):
    (trial,) = folder.glob(f"trial-{n}-{rank}.*")
    lines = (trial / "raw.log").read_text().splitlines()

    def one(name):
        (line,) = [l for l in lines if l.startswith(name + " ")]
        return line

    require(lines[-1] == "DECISION ready=1 fallback=1 accepted=0", "missing stop")
    stamps = [one(tag).split()[1] for tag in ["TRAIN", "TEST"]]
    require(stamps[0] != stamps[1] and all(len(bytes.fromhex(t)) == 32 for t in stamps), "inputs")
    require(fields(one("STORAGE"))["compact"] == int(precision == "compact"), "storage")
    require(0 < fields(one("SETUP"))["total_ms"] < math.inf, "setup")
    if n == 8:
        require("ZERO PASS" in lines and 0 <= float(one("PROBE").split()[1]) < 1e-4, "smoke")
    run = fields(one("RUN projected"))
    require(
        run["rank"] == rank and run["rc"] == 1 and run["mv"] == 28 and run["calls"] >= 30, "cap"
    )
    require(
        0 < run["projection_ms"] <= run["delivery_ms"] < math.inf
        and 1e-10 < run["worst"] < math.inf,
        "stop",
    )
    for mode in ["training", "fallback-control"]:
        line = one("RUN " + mode)
        result = fields(line)
        require(
            result["rc"] == result["switched"] == 0
            and result["rank"] == rank
            and 0 < result["delivery_ms"] < math.inf
            and 0 <= result["worst"] <= 1e-10,
            "control",
        )
        require(lines[lines.index(line) + 1].startswith("VERIFY workers=16 "), "unverified")
    errors = [
        json.loads(s.split("errors=")[1]) for s in lines if s.startswith("VERIFY workers=16 ")
    ]
    require(
        len(errors) == 2 and all(len(e) == 16 and all(0 <= v <= 1e-10 for v in e) for e in errors),
        "CPU",
    )
    print(
        precision,
        n,
        rank,
        "STOP",
        run["mv"],
        "projection",
        round(run["projection_ms"], 3),
        "ms/input, candidate + control",
        round(run["delivery_ms"] + result["delivery_ms"], 3),
    )
    return stamps, max(map(max, errors))


def report():
    errors = []
    for n in (8, 24):
        inputs = set()
        for precision, folder in [("compact", root), ("double", root / "fp64")]:
            for rank in [32, 64]:
                stamps, worst = shad(folder, n, rank, precision)
                inputs.add(tuple(stamps))
                errors.append(worst)
        require(len(inputs) == 1, "field mismatch")
    print("SHAD training + Pair12 controls:", 32 * len(errors), "checks, max", max(errors))
    identities = {}
    timings = {}
    errors = []
    for method in ["shift", "pam", "crest", "pam-os"]:
        times = []
        for k in range(3):
            batch = f"F{k}"
            rows = raw_samples(root, {"batch": batch, "method": method, "width": 12})
            log = (root / f"{batch}-{method}-12.log").read_text()
            require(f"/bin/{method}/lib269_clean.so" in log, "library mismatch")
            require(("PAM registers=" in log) == method.startswith("pam"), "kernel mismatch")
            validate({"batch": batch, "method": "GPU12", "phase": "rank"}, rows, identities)
            for row in rows:
                errors.extend(row["cpu"])
            times.append(rows[1]["delivery_ms"] / 16)
        timings[method] = times
        ratio = median(t / b for t, b in zip(times, timings["shift"]))
        print(method, "median", round(median(times), 4), "ms/input; paired ratio", round(ratio, 5))
    print("Matched solves, including warmups:", len(errors), "checks, max", max(errors))


if __name__ == "__main__":
    report()
