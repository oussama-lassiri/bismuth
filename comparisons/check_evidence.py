"""Verify the frozen sample counts and calculate the headline results."""
import csv
from math import isfinite
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent / "evidence"


def read(name, count):
    with (ROOT / f"{name}.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != count:
        raise ValueError(f"{name} expected {count} groups, saw {len(rows)}")
    return rows


def results(name, count):
    data = {}
    for row in read(name, count):
        key = tuple(row[k] for k in ("run", "case", "size", "count_or_rhs", "workers", "provider"))
        samples = [int(row[f"ns{i}"]) for i in range(1, 7)]
        error = float(row["max_error"])
        if key in data or min(samples) <= 0 or not isfinite(error) or error < 0:
            raise ValueError(f"invalid row {key}")
        data[key] = median(samples)
    return data


for label, expected in (("one-cpu", 333), ("four-cpu", 199)):
    data = results(label, expected)
    for provider, tag in (("onemkl", "MKL"), ("openblas", "OB"), ("blis", "BLIS"),
                          ("faer", "MKL"), ("oxiblas", "MKL")):
        pairs = [(data[(*key[:-1], "bismuth")], ns) for key, ns in data.items()
                 if key[0] == f"products-{tag}_LIB" and key[1] != "Batch" and key[-1] == provider]
        if pairs:
            print(f"{label}   Bismuth faster than {provider}   {sum(a < b for a,b in pairs)}/{len(pairs)}")

results("products", 250)
results("solves", 228)
schedule = results("schedule", 224)
for order in ("a", "b"):
    ratios = [ns / schedule[(f"prev/{order}", *key[1:])] for key, ns in schedule.items()
              if key[0] == f"next/{order}" and int(key[2]) <= 384 and int(key[4]) > 1]
    print(f"schedule {order}   faster {sum(v < 1 for v in ratios)}/{len(ratios)}   median change {median(ratios)-1:+.1%}")

hashes = {}
for row in read("tables", 36):
    size = int(row["side"])
    signature = row["output_sha256"]
    delta = float(row["max_component_delta_vs_interim"])
    if row["implementation"] != "mkl":
        if hashes.setdefault(size, signature) != signature or delta != 0:
            raise ValueError(f"unmatched Bismuth output for {size}")
    elif not 0 <= delta <= 1e-6:
        raise ValueError(f"vendor error for {size}")
    ms = median(float(row[f"ms{i}"]) for i in (1, 2, 3))
    if ms != float(row["median_ms"]):
        raise ValueError(f"wrong median at {size}")
    if row["run"] == "final":
        print(size, row["implementation"], ms, "ms", row["peak_kib"], "KiB")
if set(hashes) != {800, 1024, 1040, 1296, 1300, 1312}:
    raise ValueError("incomplete size sweep")
