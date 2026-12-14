"""One record per input. Ratios above one mean Bismuth took longer."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys
from io import TextIOWrapper
from zipfile import ZipFile

SEEDS = {4123: [9,16,31,64,127,256,513,1031,63,96,129], 643601: [], 519259: []}
PEERS = ("mkl","ob","ob34","blis","feo","faer","oxi")
VECTOR = ("mkl_sv","ob_sv","ob34_sv","blis_sv")
FIELDS = "type index d rhs flags pad alpha".split()
PASSES = "abcd"
REPEATS = "efgh"


def state(ratios):
    if min(ratios) > 1.05:
        return "slower"
    return "faster" if max(ratios) < 1 / 1.05 else "unclear"


def score(directory, seed):
    data = defaultdict(dict)
    hashes = defaultdict(set)
    dims = SEEDS[seed].copy()
    if not dims:
        rng = seed
        for _ in range(4):
            rng = (rng*6364136223846793005+1) % (1 << 64)
            dims.append(19+(rng >> 32) % 781)
    for letter in PASSES+REPEATS:
        archive_name = letter if letter in PASSES else REPEATS
        with ZipFile(directory / f"{archive_name}.zip") as archive, TextIOWrapper(
            archive.open(f"{seed}-{letter}.csv"), encoding="ascii"
        ) as stream:
            for r in csv.DictReader(stream):
                key = tuple(r[k] for k in FIELDS)
                slot = letter, r["impl"]
                samples = [int(r[f"ns{i}"]) for i in range(1,10)]
                eps = 2 ** (-23 if r["type"]=="f32" else -52)
                if (slot in data[key] or min(samples)<=0 or int(r["first_ns"])<=0
                        or not 0 <= float(r["residual"]) <= 8*int(r["d"])*eps):
                    raise ValueError(f"invalid record {seed} {key} {slot}")
                if r["impl"] in ("normal","base"):
                    hashes[key].add(r["hash"])
                data[key][slot] = [median(samples),median(samples[::2]),median(samples[1::2])]

    expected = {(ty,str(i),str(d),str({8:2,9:7,10:16}.get(i,1)),str(f),
                 str(5*((i+f//2)%2)), "-0.75" if (i+f//4)%2 else "1")
                for ty in ("f32","f64") for i,d in enumerate(dims) for f in range(16)}
    if set(data)!=expected:
        raise ValueError(f"missing or unexpected inputs for seed {seed}")
    for key,times in data.items():
        peers = PEERS + (VECTOR if key[3]=="1" else ())
        required = {(p,i) for p in PASSES for i in ("base","interim","normal",*peers)}
        required.update((p,i) for p in REPEATS for i in ("base","interim","normal"))
        if set(times)!=required or len(hashes[key])!=1:
            raise ValueError(f"unmatched controls or changed output {seed} {key}")

        def ratios(impl, passes=PASSES):
            return [x/y for p in passes for x,y in zip(times[p,"normal"],times[p,impl])]

        f = int(key[4])
        group = "multiple" if key[3]!="1" else (
            "dots" if bool(f&1)!=bool(f&4) else "columns")
        row = [seed,*key,group]
        for impl in ("base","interim"):
            values = ratios(impl,PASSES+REPEATS)
            row.extend([state(values),state(values[:12]),state(values[12:]), *[round(v,6) for v in values[::3]]])
        for field in (PEERS,peers):
            ahead = [i for i in field if state(ratios(i))=="slower"]
            status = "slower" if ahead else (
                "faster" if all(state(ratios(i))=="faster" for i in field) else "unclear")
            row.extend([status,"|".join(ahead)])
        for p in PASSES:
            best = min(peers,key=lambda i: times[p,i][0])
            ns = times[p,"normal"][0]
            row.extend([ns,best,times[p,best][0],round(ns/times[p,best][0],6)])
        yield row


if __name__=="__main__":
    root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
    scores = [row for seed in SEEDS for row in score(root,seed)]
    writer = csv.writer(sys.stdout,lineterminator="\n")
    header = ["seed",*FIELDS,"group"]
    for name in ("base","interim"):
        header.extend([name,name+"_initial",name+"_repeat",*(f"{name}_{p}" for p in PASSES+REPEATS)])
    header.extend(["matrix","matrix_ahead","external","external_ahead"])
    for p in PASSES:
        header.extend([f"{s}_{p}" for s in ("ns","best","best_ns","ratio")])
    writer.writerow(header)
    writer.writerows(scores)
