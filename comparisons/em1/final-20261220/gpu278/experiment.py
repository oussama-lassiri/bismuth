"""GPU278: screen on the tuning field, freeze, then time paired resident reports on held-out fields."""

import json
import math
import os
import re
import sys
from pathlib import Path
from statistics import median

from paired import score
from roster import CASES, INCUMBENTS, basis, ours, roster
from trials import compare, launch, require, sha
from validate import validate

ROUNDS = 3


def freeze(case, costs):
    """Fastest Duet engine, the two fastest QUDA settings, and the incumbents. Rejected settings have no cost."""
    require(costs and all(0 < v < math.inf for v in costs.values()), "bad tuning cost")
    order = sorted(costs, key=lambda a: (costs[a], a))
    mine = [a for a in order if ours(a)]
    rivals = [a for a in order if not ours(a)]
    require(mine and len(rivals) >= 2, "too few settings survived tuning")
    missing = [a for a in INCUMBENTS[case] if a not in costs]
    require(not missing or missing != INCUMBENTS[case], "no incumbent survived tuning")
    return [mine[0], *dict.fromkeys(rivals[:2] + [a for a in INCUMBENTS[case] if a in costs])]


def schedule(arms, index):
    if index == 0:
        for a in arms:
            yield "tune", 0, a
        return
    for a in arms:
        yield "audit", -1, a
    for r in range(ROUNDS):
        order = arms[r % len(arms) :] + arms[: r % len(arms)]
        for a in order if index == 1 else reversed(order):
            yield "measure", r, a


def artifact(path, value, replay):
    text = json.dumps(value, allow_nan=False, sort_keys=True) + "\n"
    if replay:
        require(path.read_text() == text, f"replay mismatch: {path}")
    else:
        with path.open("x") as out:
            out.write(text)


def phase_root(case, index, smoke):
    return Path(("smoke" if smoke else "a100") + f"-{case}-{index}")


def run(n, case, index, replay, smoke=False):
    """One phase. Replaying recomputes every decision from the logs."""
    require(index in range(3) and case in CASES and (not smoke or n == 8), "bad phase")
    field = CASES[case].fields[n][index]
    vectors = basis(case, field, n)
    root = phase_root(case, index, smoke)
    configs = roster(case)
    if index:
        arms, lock = run(n, case, 0, True, smoke)  # from the full tuning evidence, every time
    else:
        arms, lock = list(configs), None
    hashes = {name: h for h, name in (l.split() for l in Path("inputs.sha256").read_text().splitlines())}
    require(len({hashes[f] for f in CASES[case].fields[n]}) == 3, "field reuse")
    if not replay:
        require(
            (n == 8 and smoke)
            or (n == 24 and os.getenv("REQUIRE_A100") == "1" and os.getenv("SLURM_JOB_ID") and not os.getenv("LOCAL_MPICH")),
            "wrong allocation",
        )
        for path in [field, vectors]:
            require(sha(path) == hashes[path], "input changed")
        root.mkdir()
    artifact(
        root / "visit.json",
        {
            "arms": arms,
            "case": case,
            "field": hashes[field],
            "basis": hashes[vectors],
            "build": sha("build.sha256"),
            "lock": lock,
        },
        replay,
    )
    rows, refs, costs, rejected = [], {}, {}, {}
    visits = list(schedule(arms, index))
    for j, (step, r, arm) in enumerate(visits, 1):
        name = f"{step}-{r}-{arm}"
        log, table, receipt = (root / (name + s) for s in (".log", ".table", ".json"))
        if arm in rejected:
            continue
        if replay:
            code = json.loads(receipt.read_text())["code"]
        else:
            print("START", root, j, "/", len(visits), name, flush=True)
            args = [field, n, CASES[case].mass, configs[arm].method, step, table, n, vectors]
            code = launch(log, args, case, arm, configs[arm], smoke)
        row = {"step": step, "round": r, "arm": arm, "raw": sha(log), "code": code}
        try:
            require(code == 0, f"exit code {code}")
            stats = validate(log.read_text(errors="replace").splitlines(), case, arm, n, field, step)
        except (ValueError, KeyError, IndexError) as error:
            # Rule fixed in advance: a QUDA setting that fails drops out and is listed. A Duet engine that fails may
            # drop out of tuning, but on a held-out field its failure is a loss for the case.
            rejected[arm] = " ".join(str(error).split())[:160]
            row["rejected"] = rejected[arm]
            artifact(receipt, row, replay)
            rows.append(row)
            print("REJECTED", case, index, name, rejected[arm], flush=True)
            if index and ours(arm):
                print("LOST", case, field, arm, "failed on a held-out field", flush=True)
                raise ValueError("Duet failed on a held-out field; this case counts as lost") from error
            continue
        row["stats"] = stats
        if step == "tune":
            costs[arm] = stats["proxy_ms"]
        else:
            if replay:
                data = json.loads(receipt.read_text())
                row.update(errors=data["errors"], digest=data["digest"])
                if table.exists():
                    require(sha(table) == row["digest"], "retained table changed")
            else:
                require(table.stat().st_size == 2 * n * 800 * 800 * 16, "table size")
                row.update(errors={k: compare(n, ref, table) for k, ref in refs.items()}, digest=sha(table))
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
        artifact(receipt, row, replay)
        rows.append(row)
        if not replay:
            print("CHECKED", root, j, "/", len(visits), name, stats, flush=True)
    if not index:
        selected = freeze(case, costs)
        choice = root / "frozen.json"
        artifact(
            choice,
            {
                "selected": selected,
                "proxy_ms": costs,
                "steps": {r["arm"]: r["stats"]["steps"] for r in rows if "stats" in r},
                "rejected": rejected,
                "roster": configs,
                "evidence": [r["raw"] for r in rows],
            },
            replay,
        )
        print("FROZEN", case, selected, sha(choice))
        return selected, sha(choice)
    survivors = [a for a in arms if a not in rejected]
    require(len(survivors) >= 2 and "bicg-h16" in survivors, "the main rival did not finish")
    times = [(field, r["round"], r["arm"], r["stats"]["ms"] / 1000) for r in rows if r["step"] == "measure" and r["arm"] in survivors]
    return survivors, times


def report(n, case, smoke=False):
    seen = []
    for index in (1, 2):
        if (phase_root(case, index, smoke) / "visit.json").exists():
            seen.append((index, *run(n, case, index, True, smoke)))
    selected, _ = run(n, case, 0, True, smoke)
    frozen = json.loads((phase_root(case, 0, smoke) / "frozen.json").read_text())
    for a in sorted(frozen["proxy_ms"], key=frozen["proxy_ms"].get):
        print("TUNING", case, a, "proxy_s", round(frozen["proxy_ms"][a] / 1000, 3), "steps", round(frozen["steps"][a], 2), "finalist", a in selected)
    for a, why in frozen["rejected"].items():
        print("TUNING_REJECTED", case, a, why)
    require(len(seen) == 2, "both held-out fields are needed for a verdict")
    arms = [a for a in seen[0][1] if a in seen[1][1]]
    rows = [t for _, _, times in seen for t in times if t[2] in arms]
    fields = CASES[case].fields[n][1:]
    ratios, limiting, worst = score(arms[0], arms[1:], fields, range(ROUNDS), rows)
    for index, field in enumerate(fields, 1):
        folder = phase_root(case, index, smoke)
        for arm in arms:
            times = [t for f, _, a, t in rows if f == field and a == arm]
            audit = json.loads((folder / f"audit--1-{arm}.json").read_text())["stats"]
            print("SECONDS", case, field, arm, [round(t, 4) for t in times], "median", round(median(times), 4),
                  "steps", round(audit["steps"], 2), "audit_max_cpu", audit["max_cpu"])
    for (field, arm), vals in ratios.items():
        print("PAIRED", case, field, arms[0], arm, [round(v, 5) for v in vals], "median", round(median(vals), 5))
    if not smoke:
        note = "one Em1-like Markov chain, not the group's ensemble" if CASES[case].laph else "synthetic field"
        print("RESULT", case, arms[0], "limiting", *limiting, "worst", round(worst, 5), "beats_half_time", worst < 0.5, "|", note)
    print("COMPLETE", "smoke" if smoke else "resident_800", case)


if __name__ == "__main__":
    mode, case, phase = sys.argv[1:]
    require(mode in ("run", "replay", "smoke", "read-smoke"), "mode")
    smoke = "smoke" in mode
    size = 8 if smoke else 24
    if phase == "report":
        report(size, case, smoke)
    else:
        run(size, case, int(phase), mode in ("replay", "read-smoke"), smoke)
