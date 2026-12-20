"""Reconcile the CPU261 PAIR/RIVAL excerpts with the three reported rounds."""
import csv
from math import isclose
from pathlib import Path
from statistics import median


def load(suffix):
    with Path(__file__).with_name(f"CPU261{suffix}.csv").open() as source:
        for record in csv.DictReader(source):
            yield {k: v if k in ("method", "case") else float(v) for k, v in record.items()}


scores = {row["method"]: row for row in load("")}
teams = list(load("-detail"))
runs = list(load("-clocks"))
assert len(teams) == 12 and [r["run"] for r in runs] == [0, 1, 2]
for i, run in enumerate(runs):
    rival = run["open_setup_s"] + 32 * run["open_s_per_input"]
    assert isclose(rival, scores["deflated"][f"run{i}"]) and 0 <= run["open_worst"] <= 1e-10
    for name in ("shared", "grid12"):
        method = name + "-spread"
        pair = [r for r in teams if r["method"] == method and r["run"] == i]
        assert sorted(r["start"] for r in pair) == [0, 16]
        assert all(r["fallbacks"] == 0 and 0 <= r["worst"] <= 1e-10 for r in pair)
        row = max(pair, key=lambda r: r["solve_s"])
        assert row["solve_s"] == scores[method][f"run{i}"]
        run[name + "_post_setup"] = (row["solve_s"] - row["build_s"]) / 32
        run[name + "_peak_sum_kib"] = sum(r["peak_kib"] for r in pair)
        run[name + "_wall_ratio"] = run[name + "_wall_s"] / run["open_wall_s"]
        print(i, method, "slower team start", row["start"], "region + exchange",
              row["interior"] + row["exchange"], "map", row["coarse"] + row["transfer"])
for key in runs[0]:
    if key != "run":
        print(key, median(r[key] for r in runs))
