"""Generate per-case timing ratios. A value above one means the candidate took longer."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys


def load(path):
    data = defaultdict(dict)
    with path.open() as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in ("suite", "type", "n", "k", "flags", "pad"))
            slot = row["pass"], row["impl"]
            samples = [int(row[f"ns{i}"]) for i in range(1, 13)]
            if slot in data[key] or float(row["error"]) != 0 or min(samples) <= 0:
                raise ValueError(f"invalid sample {key} {slot}")
            data[key][slot] = [median(samples), median(samples[::2]), median(samples[1::2])]
    return data


def report(path):
    data = load(path)
    followup = load(path.with_name("recheck.csv"))
    if set(followup) != {key for key in data if key[0] == "edges"} or len(data) != 250:
        raise ValueError("unmatched recheck cases")
    peers = ("mkl", "ob", "blis")
    required = {(p, i) for p in "ab" for i in ("interim", "base", "candidate", *peers)}
    for suite, count in (("square", 30), ("random", 40), ("edges", 55)):
        for ty in ("f32", "f64"):
            if sum(k[:2] == (suite, ty) for k in data) != count:
                raise ValueError(f"incomplete {suite} {ty}")

    for key, times in data.items():
        if set(times) != required:
            raise ValueError(f"incomplete {key}")

        if key in followup:
            if set(followup[key]) != {(p, i) for p in "cdef" for i in ("interim", "base", "candidate")}:
                raise ValueError(f"incomplete recheck {key}")
            times.update(followup[key])

        def ratios(impl, passes="ab"):
            return [x/y for p in passes for x, y in zip(times[p, "candidate"], times[p, impl])]

        def state(r):
            return "slower" if min(r) > 1.05 else "faster" if max(r) < 1/1.05 else "unclear"

        n, k = map(int, key[2:4])
        ty_is_double = key[1] == "f64"
        eligible = 96 <= n < 256 and (ty_is_double or k >= 128) and k <= 384 and n*n*k >= 1 << 20
        peer = max(peers, key=lambda x: min(ratios(x)))
        versus = "slower" if min(ratios(peer)) > 1.05 else (
            "faster" if all(state(ratios(x)) == "faster" for x in peers) else "unclear")
        def pair(x, passes="ab"):
            return [round(v, 5) for v in ratios(x, passes)[::3]]

        extra = [""] * 8
        if key in followup:
            extra = []
            for passes in ("cd", "ef"):
                extra.extend([*pair("base", passes), state(ratios("base", passes)), state(ratios("interim", passes))])
        yield [*key, int(eligible), *pair("base"), state(ratios("base")),
               *pair("interim"), state(ratios("interim")), peer, *pair(peer), versus, *extra]


if __name__ == "__main__":
    raw = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("raw.csv")
    results = list(report(raw))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("suite,type,n,k,flags,pad,eligible,base_a,base_b,base,interim_a,interim_b,interim,peer,peer_a,peer_b,native,base_c,base_d,repeat_base,repeat_interim,base_e,base_f,final_base,final_interim".split(","))
    writer.writerows(results)
