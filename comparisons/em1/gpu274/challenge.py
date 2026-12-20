"""One fixed mass per allocation; score only after independent calibration."""

import json
import sys
from pathlib import Path
from statistics import median

from screen import validate
from trials import MASSES, build_hashes, launch, raw_samples, require, sha

from plan import FIELDS, VARIANTS, actual, schedule


def execute(mass, smoke, replay):
    require(mass in MASSES, "mass")
    folder = Path(("test-" if smoke else "rank-") + mass)
    manifest = build_hashes()
    if not replay:
        (folder / "tuning").mkdir(parents=True)
        for field in ["0x526600"] if smoke else FIELDS:
            require(sha(field) == manifest[field], "changed field")
    ids, table, devices = {}, {}, set()
    count = 0
    with (folder / "order.jsonl").open("r" if replay else "x") as f:
        for row in schedule(mass, smoke):
            m, w = row["method"], row["width"]
            bi = m in VARIANTS
            variant = VARIANTS.get(m, "base")
            code = actual(mass, m)
            name = "{batch}-{method}-{width}".format(**row)
            entry = dict(row, sha=manifest[row["field"]], variant=variant, selector=code, mass=mass)
            if replay:
                require(json.loads(next(f)) == entry, "wrong order or inputs")
            else:
                print(json.dumps(entry), file=f, flush=True)
                args = [
                    row["field"],
                    8 if smoke else 24,
                    MASSES[mass],
                    row["batch"],
                    row["t"],
                    code,
                    w,
                    "pinned",
                    "device" if bi else "direct",
                ]
                launch(folder, name, "clean" if bi else "paired_quda", args, variant)
            samples = raw_samples(folder, row)
            validate(dict(row, method=code), samples, ids)
            devices.update(s["gpu_uuid"] for s in samples)
            require(len(devices) == 1, "mixed devices")
            lines = (folder / (name + ".log")).read_text(errors="replace").splitlines()
            sub = "" if variant == "base" else variant + "/"
            lib = "/bin/" + sub + "lib269_clean.so" if bi else "/libquda.so"
            require(any(l.startswith("LOADED ") and l.endswith(lib) for l in lines), "binary")
            if row["phase"] == "prime":
                print(
                    "PRIME",
                    name,
                    [(s["tune_entries_before"], s["tune_entries_after"]) for s in samples],
                    flush=True,
                )
                continue
            ms = samples[1]["delivery_ms"] / 16
            table.setdefault(row["field"], {}).setdefault(f"{m}/{w}", []).append(ms)
            print(
                "CHECKED",
                name,
                "ms/input",
                ms,
                "first_ms",
                samples[0]["elapsed_ms"],
                "worst",
                max(max(t["cpu"]) for t in samples),
                flush=True,
            )
            count += 1
        if replay:
            require(not f.read(), "extra records")
    ratios = []
    for field, times in table.items():
        for arm, values in times.items():
            paired = [a / b for a, b in zip(times["DUET/16"], values)]
            print("RAW", field, arm, values, "DUET/arm", paired, median(paired))
            if arm.split("/")[0] not in VARIANTS:
                ratios.append(median(paired))
    if not smoke:
        print(
            "DECISION",
            mass,
            "delivery DUET/QUDA worst",
            max(ratios),
            "lead",
            max(ratios) < 1,
            "half_time",
            max(ratios) <= 0.5,
        )
    print("COMPLETE", folder, count, "visits")


if __name__ == "__main__":
    require(sys.argv[2] in ("rank", "smoke"), "phase")
    execute(sys.argv[1], sys.argv[2] == "smoke", "replay" in sys.argv)
