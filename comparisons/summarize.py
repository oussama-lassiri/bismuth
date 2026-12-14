"""Reduce complete comparison logs. Keep provider medians and the two orders separate."""
import argparse
from collections import defaultdict
import csv
from math import isfinite
from pathlib import Path
from statistics import median
import sys


def load(path):
    groups = defaultdict(dict)
    with path.open(newline="") as stream:
        for r in csv.DictReader(stream):
            if "family" in r:
                case = (r["family"], r["n"], r["rhs"])
                method = r["path"]
                err = float(r["max_relative_column_error"])
                limit = 1e-11
            else:
                case = (r["op"], "x".join(r[t] for t in ("m", "n", "k")), r["count"])
                method = "product"
                err = float(r["max_abs_error"])
                limit = 1e-12 * int(r["k"])**0.5
            key = (*case, r["threads"], r["provider"])
            index = int(r["round"])
            ns = int(r["ns"])
            if index in groups[key] or not 1 <= index <= 6 or ns <= 0 or not 0 <= err <= limit:
                raise ValueError(f"{path} invalid sample {key}, round {index}")
            if r["order"] != ("forward" if index % 2 else "reverse"):
                raise ValueError(f"{path} wrong timing order for {key}")
            groups[key][index] = (ns, err, method)
    if not groups:
        raise ValueError(f"{path} has no samples")
    for key, group in groups.items():
        if len(group) != 6 or (*key[:-1], "bismuth") not in groups:
            raise ValueError(f"{path} has incomplete samples for {key}")
    return groups


def measure(rows, parity=None):
    return median(v[0] for i, v in rows.items() if parity is None or i % 2 == parity)


def summarize(groups, baseline=None, margin=0.05):
    if not isfinite(margin) or margin < 0:
        raise ValueError("invalid regression margin")
    if baseline is not None and groups.keys() != baseline.keys():
        raise ValueError("baseline must contain the same cases and providers")
    for key, rows in groups.items():
        control = groups[(*key[:-1], "bismuth")]
        timings = [measure(rows, p) for p in (None, 1, 0)]
        methods = "+".join(sorted({v[2] for v in rows.values()}))
        deltas = []
        if baseline is not None:
            deltas = [ns/measure(baseline[key], p)-1 for ns, p in zip(timings, (None, 1, 0))]
        yield [*key, methods, *timings, round(timings[0]/measure(control), 4),
               max(v[1] for v in rows.values()),
               round(100*deltas[0], 3) if deltas else "",
               "review" if deltas and min(deltas) > margin else ""]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--margin", type=float, default=0.05)
    args = parser.parse_args()
    result = list(summarize(load(args.log), load(args.baseline) if args.baseline else None, args.margin))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "size", "count_or_rhs", "threads", "provider", "method",
                     "median_ns", "forward_ns", "reverse_ns", "time_over_bismuth",
                     "max_error", "time_change_pct", "flag"])
    writer.writerows(result)
