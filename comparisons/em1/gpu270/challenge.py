"""Fresh-field Light challenge. Primary treatment PAIR12 is fixed before scoring."""

import json
import sys
from pathlib import Path
from statistics import median

from screen import validate
from trials import build_hashes, launch, raw_samples, require, sha

VARIANTS = {
    "GPU8": "base",
    "GPU12": "base",
    "PAIR12": "shift",
    "STREAM12": "stream",
    "BOTH12": "both",
}
FIELDS = ["0x526603", "0x526604"]


def schedule(smoke):
    for k in range(1 if smoke else 3):
        for f, field in enumerate(["0x526600"] if smoke else FIELDS):
            arms = [(m, 16) for m in VARIANTS] + [("MG", w) for w in (1, 4, 16)]
            offset = k * len(arms) // 3
            arms = arms[offset:] + arms[:offset]
            if f:
                arms.reverse()
            for method, width in arms:
                yield {
                    "field": field,
                    "batch": f"V{f}l{k}",
                    "t": 2 if smoke else 8 * k + 8,
                    "method": method,
                    "width": width,
                }


def execute(folder, smoke, replay):
    plan = list(schedule(smoke))
    manifest = build_hashes()
    record = folder / "order.jsonl"
    if not replay:
        (folder / "tuning").mkdir(parents=True)
        for field in {r["field"] for r in plan}:
            require(sha(field) == manifest[field], "changed field")
    ids, table, devices = {}, {}, set()
    with record.open("r" if replay else "x") as f:
        for row in plan:
            m, w = row["method"], row["width"]
            actual = "GPU12" if m in ("PAIR12", "STREAM12", "BOTH12") else m
            variant = VARIANTS.get(m, "base")
            name = "{batch}-{method}-{width}".format(**row)
            entry = dict(**row, sha=manifest[row["field"]], variant=variant)
            if replay:
                require(json.loads(next(f)) == entry, "wrong order or inputs")
            else:
                print(json.dumps(entry), file=f, flush=True)
                args = [
                    row["field"],
                    8 if smoke else 24,
                    "-0.33",
                    row["batch"],
                    row["t"],
                    actual,
                    w,
                    "pinned",
                    "direct" if m == "MG" else "device",
                ]
                launch(folder, name, "paired_quda" if m == "MG" else "clean", args, variant)
            samples = raw_samples(folder, row)
            validate(dict(row, method=actual, phase=folder.name), samples, ids)
            devices.update(s["gpu_uuid"] for s in samples)
            require(len(devices) == 1, "mixed devices")
            lines = (folder / (name + ".log")).read_text(errors="replace").splitlines()
            lib = (
                "/libquda.so"
                if m == "MG"
                else "/bin/" + ("" if variant == "base" else variant + "/") + "lib269_clean.so"
            )
            require(any(l.startswith("LOADED ") and l.endswith(lib) for l in lines), "wrong binary")
            s = samples[1]
            ms = s["delivery_ms"] / 16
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
        if replay:
            require(not f.read(), "extra records")
    ratios = []
    for field, times in table.items():
        for arm, values in times.items():
            paired = [a / b for a, b in zip(times["PAIR12/16"], values)]
            print("RAW", field, arm, values, median(values), "PAIR12/arm", paired, median(paired))
            if arm.startswith("MG/"):
                ratios.append(median(paired))
    if not smoke:
        print(
            "DECISION PAIR12 / QUDA worst paired median",
            max(ratios),
            "lead",
            max(ratios) < 1,
            "ten_percent",
            max(ratios) <= 0.9,
        )
    print("COMPLETE", folder, len(plan), "visits", len(ids), "input batches")


if __name__ == "__main__":
    require(sys.argv[1] in ("rank", "smoke"), "phase")
    execute(Path(sys.argv[1]), sys.argv[1] == "smoke", "replay" in sys.argv)
