"""Rebuild per-input scores. Every ratio is candidate time over control time."""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

PEERS = ("mkl", "ob34", "ob", "blis", "feo", "eigen")
IMPLS = ("base", "interim", "candidate", *PEERS)
FIELDS = "type index mode m n k ta tb pad alpha beta".split()
PASSES = "abcd"


def state(values):
    if min(values) > 1.05:
        return "slower"
    if max(values) < 1 / 1.05:
        return "faster"
    return "unclear"


def score(directory, seed):
    data = defaultdict(dict)
    hashes = defaultdict(set)
    for letter in PASSES:
        with (directory / f"{seed}-{letter}.csv").open() as stream:
            for r in csv.DictReader(stream):
                key = tuple(r[f] for f in FIELDS)
                slot = r["pass"], r["impl"]
                samples = [int(r[f"ns{i}"]) for i in range(1, 10)]
                error = float(r["error"])
                k = int(r["k"])
                # The driver enforces a tighter, componentwise bound on every call.
                eps = 2 ** (-23 if r["type"] == "f32" else -52)
                bound = 0 if int(r["index"]) < 12 else eps * (k+3) * (k+1)
                if (r["pass"] != letter or slot in data[key] or min(samples) <= 0
                        or int(r["first_ns"]) <= 0 or not math.isfinite(error) or not 0 <= error <= bound):
                    raise ValueError(f"invalid record {seed} {key} {slot}")
                if r["impl"] in ("base", "candidate"):
                    hashes[key].add(r["hash"])
                data[key][slot] = [median(samples), median(samples[::2]), median(samples[1::2])]

    required = {(p, i) for p in PASSES for i in IMPLS}
    cells = {(t, str(idx), str(mode)) for t in ("f32", "f64") for idx in range(17) for mode in range(6)}
    if len(data) != len(cells) or {k[:3] for k in data} != cells:
        raise ValueError(f"unmatched cells for seed {seed}")
    for key, times in data.items():
        if set(times) != required or len(hashes[key]) != 1:
            raise ValueError(f"unmatched controls or changed output {seed} {key}")

        def ratios(impl):
            return [x/y for p in PASSES for x, y in zip(times[p, "candidate"], times[p, impl])]

        row = [seed, *key, int(int(key[2]) < 4)]
        for impl in ("base", "interim"):
            values = ratios(impl)
            row.extend([state(values), *[round(x, 6) for x in values[::3]]])
        # Fastest library may change from pass to pass. Require the same rival
        # throughout for a confirmed loss and beat every rival for a win.
        wins = [i for i in PEERS if state(ratios(i)) == "slower"]
        result = "slower" if wins else (
            "faster" if all(state(ratios(i)) == "faster" for i in PEERS) else "unclear")
        row.extend([result, "|".join(wins)])
        for p in PASSES:
            best = min(PEERS, key=lambda i: times[p, i][0])
            ns = times[p, "candidate"][0]
            row.extend([ns, best, times[p, best][0], round(ns/times[p, best][0], 6)])
        yield row


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
    scores = [row for seed in (87439, 92614831) for row in score(root, seed)]
    out = csv.writer(sys.stdout, lineterminator="\n")
    header = ["seed", *FIELDS, "target"]
    for name in ("base", "interim"):
        header.extend([name, *(f"{name}_{p}" for p in PASSES)])
    header.extend(["native", "faster_peers"])
    for p in PASSES:
        header.extend([f"{s}_{p}" for s in ("ns", "best", "best_ns", "ratio")])
    out.writerow(header)
    out.writerows(scores)
