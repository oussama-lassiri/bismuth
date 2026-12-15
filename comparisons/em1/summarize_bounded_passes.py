from pathlib import Path
import csv, hashlib, re
import numpy as np

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

rows = []
def add(series, folder, tag, n, rounds, engines, ref):
    ref = np.asarray(ref).reshape(-1)
    for i in rounds:
        for engine in engines:
            stem = Path(folder) / (f"{tag}.{i}.{engine}" if tag else f"{i}.{engine}")
            log = Path(str(stem) + ".log")
            capture = Path(str(stem) + ".bin")
            text = log.read_text()
            got = np.fromfile(capture, "<c16")
            assert got.shape == ref.shape and np.isfinite(got).all()
            delta = abs(got - ref)
            relative = np.divide(delta, abs(ref), out=np.where(delta > 0, np.inf, 0.).astype(np.longdouble), where=ref != 0)
            bad = np.flatnonzero(relative > 1e-12)
            result = text.split("RESULT what=tables ")[-1].strip()
            rows.append([
                series, tag, n, i, engine,
                re.search(r"median_ms=([^ ]+)", result)[1],
                re.search(r"samples=\[(.*?)\]", result)[1],
                re.search(r"vmhwm_mib=([^ ]+)", result)[1],
                len(got), "%.9g" % max(delta), "%.9g" % max(relative), len(bad),
                "+".join(map(str, bad)), sha(capture), result,
            ])

for tag, n, count in [("hold264",264,8),("hold392",392,6),("hold800",800,6),("dense1216",1216,6),("dense1300",1300,6)]:
    add("draft16-vs-14", "bench-runs-v2", tag, n, range(count), ["stream","trial"],
        np.load(f"bench-data/refs/hold{n}.npy"))
for tag, n in [("hold392",392),("hold800",800),("dense1216",1216),("dense1300",1300)]:
    add("pure-openblas", "bench-rivals", tag, n, range(4), ["bismuth","ob-outer"],
        np.load(f"bench-data/refs/hold{n}.npy"))
    add("repaired-openblas", "bench-hybrid-runs", tag, n, range(4), ["bismuth","hybrid"],
        np.load(f"bench-data/refs/hold{n}.npy"))
add("repeated-batch6", "bench-batch", "", 800, range(4), ["stream","trial","pure","hybrid"],
    np.tile(np.load("bench-data/refs/hold800.npy"), 6))
with Path("comparisons-table-pass.csv").open("x", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["series","cell","n","round","engine","median_ms","samples","peak_mib","entries",
                     "max_abs","max_rel","bad_count","bad_indices","output_sha256","result"])
    writer.writerows(rows)
print(len(rows), sha("comparisons-table-pass.csv"))
