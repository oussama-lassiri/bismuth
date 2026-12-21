"""GPU276: screen off-field, freeze finalists, then confirm paired resident reports."""

import json
import math
import os
import re
import sys
from pathlib import Path
from statistics import median

if not Path(__file__).with_name("paired.py").is_file():  # repository vs packaged kit
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paired import score

from roster import BISMUTH, INCUMBENTS, roster
from trials import MASSES, compare, launch, require, sha
from validate import validate

FIELDS = {8: ("0x526600", "0x527601", "0x527602"), 24: ("0x526601", "0x527611", "0x527612")}


def freeze(mass, costs):
    require(
        set(costs) == set(roster(mass)) and all(0 < v < math.inf for v in costs.values()),
        "incomplete tuning roster",
    )
    order = sorted(costs, key=lambda a: (costs[a], a))
    candidate = next(a for a in order if a in BISMUTH)
    rivals = [a for a in order if a not in BISMUTH][:2]
    return [candidate, *dict.fromkeys(rivals + INCUMBENTS[mass])]


def schedule(arms, index):
    if index == 0:
        for a in arms:
            yield "tune", 0, a
        return
    for a in arms:
        yield "audit", -1, a
    for r in range(3):
        order = arms[r:] + arms[:r]
        for a in order if index == 1 else reversed(order):
            yield "measure", r, a


def artifact(path, value, replay):
    text = json.dumps(value, allow_nan=False, sort_keys=True) + "\n"
    if replay:
        require(path.read_text() == text, f"replay mismatch: {path}")
    else:
        with path.open("x") as out:
            out.write(text)


def run(n, mass, index, replay, smoke=False):
    require(index in range(3) and n in FIELDS and (not smoke or n == 8), "bad phase")
    field = FIELDS[n][index]
    root = Path(("smoke" if smoke else "a100") + f"-{mass}-{index}")
    configs = roster(mass)
    if index:
        # Reconstruct the frozen choice from the full training evidence before every job.
        arms, lock = run(n, mass, 0, True, smoke)
    else:
        arms, lock = list(configs), None
    hashes = {
        name: h
        for h, name in (line.split() for line in Path(f"inputs{n}.sha256").read_text().splitlines())
    }
    require(len({hashes[f] for f in FIELDS[n]}) == 3, "field reuse")
    if not replay:
        require(
            (n == 8 and smoke)
            or (
                n == 24
                and os.getenv("REQUIRE_A100") == "1"
                and os.getenv("SLURM_JOB_ID")
                and not os.getenv("LOCAL_MPICH")
            ),
            "wrong allocation",
        )
        for path in [field, f"basis{n}"]:
            require(sha(path) == hashes[path], "input changed")
        root.mkdir()
    artifact(
        root / "visit.json",
        {
            "arms": arms,
            "mass": mass,
            "field": hashes[field],
            "basis": hashes[f"basis{n}"],
            "build": sha("build.sha256"),
            "lock": lock,
        },
        replay,
    )
    rows, refs, costs = [], {}, {}
    visits = list(schedule(arms, index))
    for j, (step, r, arm) in enumerate(visits, 1):
        a = configs[arm]
        name = f"{step}-{r}-{arm}"
        log, table = root / (name + ".log"), root / (name + ".table")
        if not replay:
            print("START", root, j, "/", len(visits), name, flush=True)
            launch(log, [field, n, MASSES[mass], a.method, step, table, n], arm, a, smoke)
        stats = validate(log.read_text(errors="replace").splitlines(), mass, arm, n, field, step)
        row = {"step": step, "round": r, "arm": arm, "stats": stats, "raw": sha(log)}
        if step == "tune":
            costs[arm] = stats["proxy_ms"]
        else:
            if replay:
                data = json.loads((root / (name + ".json")).read_text())
                row.update(errors=data["errors"], digest=data["digest"])
                if table.exists():
                    require(sha(table) == row["digest"], "retained table changed")
            else:
                require(table.stat().st_size == 2 * n * 800 * 800 * 16, "table size")
                row.update(
                    errors={k: compare(n, ref, table) for k, ref in refs.items()}, digest=sha(table)
                )
            require(
                set(row["errors"]) == set(refs)
                and re.fullmatch("[0-9a-f]{64}", row["digest"])
                and all(0 <= e <= 1e-8 for e in row["errors"].values()),
                "table check",
            )
            if step == "audit":
                refs[arm] = table
            elif not replay:
                table.unlink()
        artifact(root / (name + ".json"), row, replay)
        rows.append(row)
        if not replay:
            print("CHECKED", root, j, "/", len(visits), name, stats, flush=True)
    if not index:
        selected = freeze(mass, costs)
        choice = root / "frozen.json"
        artifact(
            choice,
            {
                "selected": selected,
                "proxy_ms": costs,
                "roster": configs,
                "evidence": [r["raw"] for r in rows],
            },
            replay,
        )
        print("FROZEN", mass, selected, sha(choice))
        return selected, sha(choice)
    return arms, [
        (field, r["round"], r["arm"], r["stats"]["ms"] / 1000)
        for r in rows
        if r["step"] == "measure"
    ]


def report(n, mass, smoke=False):
    first, rows = run(n, mass, 1, True, smoke)
    second, more = run(n, mass, 2, True, smoke)
    require(first == second, "different finalists")
    rows += more
    root = Path(("smoke" if smoke else "a100") + f"-{mass}-0")
    costs = json.loads((root / "frozen.json").read_text())["proxy_ms"]
    for a in sorted(costs, key=costs.get):
        print("TUNING_PROXY_MS", mass, a, costs[a], "finalist", a in first)
    ratios, limiting, worst = score(first[0], first[1:], FIELDS[n][1:], range(3), rows)
    for index, field in enumerate(FIELDS[n][1:], 1):
        folder = root.with_name(f"{'smoke' if smoke else 'a100'}-{mass}-{index}")
        for arm in first:
            times = [t for f, _, a, t in rows if f == field and a == arm]
            print(
                "SECONDS",
                mass,
                field,
                arm,
                times,
                "median",
                median(times),
                "range",
                min(times),
                max(times),
            )
            audit = json.loads((folder / f"audit--1-{arm}.json").read_text())["stats"]
            measured = [
                json.loads((folder / f"measure-{r}-{arm}.json").read_text())["stats"]
                for r in range(3)
            ]
            print(
                "BREAKDOWN_MS",
                mass,
                field,
                arm,
                "setup",
                [t["setup"] for t in measured],
                "warm",
                [t["warm_ms"] for t in measured],
                "audit_max_cpu",
                audit["max_cpu"],
            )
    for (field, arm), vals in ratios.items():
        print("PAIRED", mass, field, first[0], arm, vals, "median", median(vals))
    if not smoke:
        print(
            "SCREEN_ONLY",
            mass,
            first[0],
            "limiting",
            *limiting,
            "worst",
            worst,
            "below_parity",
            worst < 1,
            "half_time",
            worst <= 0.5,
            "synthetic A100; not group production",
        )
    print("COMPLETE", "smoke" if smoke else "resident_800", mass)


if __name__ == "__main__":
    mode, mass, phase = sys.argv[1:]
    require(mode in ("run", "replay", "smoke", "read-smoke"), "mode")
    smoke = "smoke" in mode
    size = 8 if smoke else 24
    if phase == "report":
        report(size, mass, smoke)
    else:
        run(size, mass, int(phase), mode in ("replay", "read-smoke"), smoke)
