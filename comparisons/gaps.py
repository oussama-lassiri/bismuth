"""Compare both process orders. Default to the archived one- and four-CPU suite."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).parent / "evidence"
FIELDS = ["run", "case", "size", "count_or_rhs", "workers", "provider", "method",
          *(f"ns{i}" for i in range(1, 7)), "max_error"]


def collect(directories):
    from summarize import load
    for directory in directories:
        for family in ("products", "outer", "solves"):
            for trial in ("a", "b"):
                run = f"{family}-{trial}"
                for key, group in sorted(load(directory / f"{run}.csv").items()):
                    methods = {v[2] for v in group.values()}
                    if len(methods) != 1:
                        raise ValueError(f"{run} changed method during {key}")
                    yield [run, *key, methods.pop(), *(group[i][0] for i in range(1, 7)),
                           max(v[1] for v in group.values())]


def inventory():
    # Keep every historically measured peer, including alternatives and reuse.
    for label in ("one", "four"):
        with (ROOT / f"{label}-cpu.csv").open() as stream:
            for row in list(csv.reader(stream))[1:]:
                family = row[0].split("-")[0]
                yield ("solves" if family == "solve" else family, *row[1:6])


def compare(rows):
    runs = {"a": {}, "b": {}}
    for run, case, size, n, workers, provider, method, *samples, error in rows:
        family, trial = run.split("-")
        key = (family, case, size, n, workers, provider)
        ns = list(map(int, samples))
        limit = 1e-11 if family == "solves" else 1e-12 * int(size.split("x")[-1])**0.5
        if family == "solves":
            allowed = {"bismuth-auto": {"mixed", "jacobi", "fallback"},
                       "bismuth-reuse": {"prefactored"}}.get(provider, {"lu"})
            valid = method in allowed and 0 <= float(error) < limit
        else:
            valid = method == "product" and 0 <= float(error) <= limit
        if key in runs[trial] or len(ns) != 6 or min(ns) <= 0 or not valid:
            raise ValueError(f"{run} invalid samples for {key}")
        runs[trial][key] = [median(ns), median(ns[::2]), median(ns[1::2])]
    if runs["a"].keys() != runs["b"].keys() or not set(inventory()) <= runs["a"].keys():
        raise ValueError("missing peer, workload or process order")

    scores = defaultdict(dict)
    for key in runs["a"]:
        family, case, size, n, workers, rival = key
        if rival in ("bismuth", "bismuth-auto", "bismuth-reuse"):
            continue
        if case == "Batch" and family == "products":
            family = "native"
        if rival.endswith("-3m"):
            family = "3m"
        for base in (["bismuth", "bismuth-auto"] if family == "solves" else ["bismuth"]):
            track = "auto" if base == "bismuth-auto" else family
            scores[track, case, size, n, workers][rival] = [
                x / y for run in runs.values() for x, y in zip(run[(*key[:-1], base)], run[key])]
    for family, case, size, n, workers, provider in runs["a"]:
        if provider == "bismuth":
            track = "native" if case == "Batch" and family == "products" else family
            if (track, case, size, n, workers) not in scores:
                raise ValueError(f"{case} {size} has no comparable control")
    for key, peers in sorted(scores.items()):
        best = max(peers, key=lambda peer: min(peers[peer]))
        ratios = peers[best]
        state = "unresolved"
        if min(ratios) > 1.05:
            state = "gap"
        elif all(max(r) < 1 / 1.05 for r in peers.values()):
            state = "lead"
        yield [*key, best, *(round(r, 4) for r in (ratios[0], ratios[3], min(ratios))), state]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="*")
    parser.add_argument("--save", type=Path, help="write the validated raw timings to a new file")
    args = parser.parse_args()
    if args.directories:
        rows = list(collect(args.directories))
    else:
        with (ROOT / "separate.csv").open() as source:
            rows = list(csv.reader(source))[1:]
    result = list(compare(rows))
    if args.save:
        with args.save.open("x", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows([FIELDS, *rows])
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["track", "case", "size", "count_or_rhs", "workers", "peer",
                  "ratio_a", "ratio_b", "minimum_ratio", "status"])
    out.writerows(result)
