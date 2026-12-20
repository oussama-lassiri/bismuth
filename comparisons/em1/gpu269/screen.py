"""Recompute all fixed paired ratios. Do not select winners per round."""

import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import median

from trials import (
    FIELDS,
    MASSES,
    RIVAL,
    build_hashes,
    raw_samples,
    require,
    run_visit,
    schedule,
    sha,
)


def validate(row, samples, identities):
    require([s["pass"] for s in samples] == [-1, 0], "incomplete pair")
    for s in samples:
        tag = ("W" if s["pass"] == -1 else "") + row["batch"]
        require(s["id"] == tag and len(s["lanes"]) == len(set(s["lanes"])) == 16, "wrong inputs")
        require(all(len(bytes.fromhex(h)) == 32 for h in s["lanes"] + [s["output"]]), "hash")
        require(
            s["input"] == hashlib.sha256(bytes.fromhex("".join(s["lanes"]))).hexdigest(), "hash"
        )
        if tag not in identities:
            require(all(set(s["lanes"]).isdisjoint(x) for x in identities.values()), "reused lane")
            identities[tag] = s["lanes"]
        require(identities[tag] == s["lanes"], "mismatched inputs")
        require(
            s["workers"] == len(s["cpu"]) == 16 and all(0 <= x <= 1e-10 for x in s["cpu"]),
            "CPU residual",
        )
        require(
            all(0 < s[k] < math.inf for k in ("verify_ms", "delivery_ms", "api_ms", "setup_ms")),
            "bad time",
        )
        require(s["delivery_ms"] + 0.001 >= s["api_ms"] + s["pack_ms"] + s["unpack_ms"], "clocks")
        method = row["method"]
        if method.startswith(("GPU", "CPU", "FOLD")):
            require(
                s["rc"] == 0 and 0 <= s["worst"] <= 1e-10 and s["mv"] > 0 and s["rst"] > 0, "solver"
            )
            if method == "CPU8":
                require(s["pack_ms"] > 0 and s["unpack_ms"] > 0, "missing CPU conversion")
            else:
                require(
                    s["folded"] == (method == "FOLD8")
                    and s["degree"] == (8 if method == "FOLD8" else int(method[3:]))
                    and s["switches"] == 0,
                    "wrong policy",
                )
                require(s["pack_ms"] == s["unpack_ms"] == 0, "unexpected CPU work")
            require(("parts" in s) == (row["phase"] == "profile"), "instrumentation")
            if "parts" in s:
                require(
                    len(s["parts"]) == 9 and all(0 <= p < math.inf for p in s["parts"]),
                    "bad profile",
                )
        else:
            require(
                len(s["true_res"]) == 16 and all(0 <= x <= 1e-10 for x in s["true_res"]), "QUDA"
            )
            require(
                len(s["iter"]) * row["width"] == 16
                and min(s["iter"]) > 0
                and 0 <= s["agreement"] <= 1e-10
                and (s["mg_setup_ms"] > 0) == (method == "MG"),
                "QUDA contract",
            )
            if row["phase"] == "rank" and s["pass"] == 0:
                require(s["tune_entries_before"] == s["tune_entries_after"], "scored tuning")


def analyze(folder, phase):
    visits = [json.loads(line) for line in (folder / "visits.jsonl").read_text().splitlines()]
    require([v["row"] for v in visits] == list(schedule(phase)), "missing or reordered visit")
    ids, table, hashes, first = {}, {}, {}, {}
    manifest = build_hashes()
    require(len({s["gpu_uuid"] for v in visits for s in v["samples"]}) == 1, "mixed devices")
    for v in visits:
        r, s = v["row"], v["samples"]
        require(s == raw_samples(folder, r), "raw delivery mismatch")
        require(v["sha"] == manifest[r["field"]], "wrong field")
        validate(r, s, ids)
        require(hashes.setdefault(r["field"], v["sha"]) == v["sha"], "field changed")
        key = r["mass"], r["field"], r["method"] + "/" + str(r["width"])
        require(0 < s[0]["elapsed_ms"] < math.inf, "first batch clock")
        first.setdefault(key, []).append(s[0]["elapsed_ms"] / 1000)
        table.setdefault(key, []).append(s[1]["delivery_ms"] / 16)
        if phase == "profile":
            print(
                "PROFILE",
                r["mass"],
                r["method"],
                r["block"],
                s[1]["mv"],
                s[1]["rst"],
                [round(p / 16, 4) for p in s[1]["parts"]],
            )
    if phase == "rank":
        require(len(set(hashes.values())) == 2, "duplicate fields")
        for key, times in table.items():
            print("RAW", *key, times, median(times))
        for mass in MASSES:
            for field in FIELDS:
                rival = RIVAL[mass] + "/16"
                a = first[mass, field, "GPU8/16"]
                b = first[mass, field, rival]
                print(
                    "FIRST_SECONDS",
                    mass,
                    field,
                    "GPU8/16",
                    a,
                    rival,
                    b,
                    "paired",
                    median(x / y for x, y in zip(a, b)),
                )
            for candidate in ["GPU8", "FOLD8"] if mass == "charm" else ["GPU8", "GPU12", "GPU6"]:
                scores = []
                for (m, f, arm), times in table.items():
                    if m != mass or arm.startswith(("GPU", "FOLD")):
                        continue
                    ratios = [a / b for a, b in zip(table[m, f, candidate + "/16"], times)]
                    print("PAIRED", m, f, candidate, arm, ratios, median(ratios))
                    if not arm.startswith("CPU"):
                        scores.append(median(ratios))
                print(
                    "DECISION",
                    mass,
                    candidate,
                    "primary" if candidate == "GPU8" else "exploratory",
                    max(scores),
                    "lead",
                    max(scores) < 1,
                    "ten_percent",
                    max(scores) <= 0.90,
                )
    print(
        "COMPLETE",
        phase,
        len(visits),
        "worst",
        max(max(s["cpu"]) for v in visits for s in v["samples"]),
    )


if __name__ == "__main__":
    phase = sys.argv[1]
    folder = Path(phase)
    if len(sys.argv) == 2:
        (folder / "tuning").mkdir(parents=True)
        hashes = {f: sha(f) for f in (["0x526600"] if phase == "smoke" else FIELDS)}
        identities = {}
        with (folder / "visits.jsonl").open("x") as out:
            for row in schedule(phase):
                samples = run_visit(folder, row)
                validate(row, samples, identities)
                print(
                    json.dumps(
                        {"row": row, "samples": samples, "sha": hashes[row["field"]]},
                        allow_nan=False,
                    ),
                    file=out,
                    flush=True,
                )
                print("CHECKED", row["batch"], row["method"], row["width"], flush=True)
    analyze(folder, phase)
