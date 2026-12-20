"""Alternate checked runs on a common set of immutable inputs. No job submission."""

import hashlib
import json
import math
import os
import statistics
import subprocess as sp
import sys
import time
from pathlib import Path

import runs
from runs import kit, local, masses, nr, pair, root


def inputs(case):
    folder = pair / case
    folder.mkdir()
    (folder / "cnfg").symlink_to(runs.gauge)
    prop = folder / "prop"
    prop.mkdir()
    tool = str(root / "bench_openblas")
    if "BI_VECTORS" in os.environ:
        vectors = str(Path(os.environ["BI_VECTORS"]).resolve())
        t = os.environ["BI_TIME"]
        sp.run([tool, "vectors", masses[case], str(nr), t, vectors], cwd=folder, check=True)
        print("SOURCE distillation vectors", digest(Path(vectors)), "time", t)
    else:
        t = "5" if runs.mode == "small" else "16"
        sp.run([tool, "generate", masses[case], str(nr), t, "1"], cwd=folder, check=True)
        print("SOURCE smoothed random vectors, time", t)
    return prop


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def hashes(prop):
    h = hashlib.sha256()
    for j in range(nr):
        h.update(digest(prop / f"Em1Per_n1.s{j + nr}").encode())
    return h.hexdigest()


def trial(case, method, i):
    if method in ("sap", "deflated", "sap3", "deflated12"):
        os.environ.pop("CHECK_DELIVERED", None)
        ns = {"deflated": 20, "deflated12": 12}.get(method, 0)
        block = "6 6 6 6" if case == "light" and not ns and not local else runs.blocks
        name = f"open-{i}-{method}"
        row = runs.rival(
            case, name, 3 if method in ("sap3", "deflated") else 5, ns, False, block
        )
        assert row["verified"].startswith(f"VERIFIED n={nr} ")
        assert 0 <= float(row["verified"].split("=")[-1]) <= 1e-10
        for j in range(nr):
            (root / name / "prop" / f"Em1Per_n1.s{j}").unlink()
        return row["solve_s"] * nr + row["setup_s"], 0
    cmd = [sys.executable, "-u", str(kit / "compare.py"), case, method, str(i)]
    if not local and len(os.sched_getaffinity(0)) != runs.count:
        cmd = ["srun", "--exact", "-N1", "-n1", "-c64", "--cpu-bind=threads"] + cmd
    out = sp.check_output(cmd, text=True)
    print(out, flush=True)
    rows = [
        json.loads(line[5:]) for line in out.splitlines() if line.startswith("PAIR ")
    ]
    assert len(rows) == 1 and rows[0]["method"] == method
    if os.getenv("BI_DELIVER") == "1":
        check = sp.check_output(
            [str(root / "bench_openblas"), "verify", masses[case], str(nr)],
            cwd=pair / case,
            text=True,
        ).strip()
        assert (
            check.startswith(f"VERIFIED n={nr} ")
            and 0 <= float(check.split("=")[-1]) <= 1e-10
        )
        runs.rival(case, f"external-{i}-{method}", external=True)
        print("DELIVERED", method, rows[0]["wall"], check, flush=True)
        for j in range(nr):
            (pair / case / "prop" / f"Em1Per_n1.s{j}").unlink()
    return rows[0]["solve"], 0


if not __debug__ or os.getenv("BI_DELIVER") != "1":
    raise RuntimeError("Both implementations must check the saved solutions")
case, repeats, *methods = sys.argv[1:]
assert case in masses and methods and len(set(methods)) == len(methods)
assert nr % 8 == 0 and int(repeats) > 0
print(
    "CASE",
    case,
    masses[case],
    "csw",
    os.getenv("BI_CSW", "1.769"),
    "inputs",
    nr,
    flush=True,
)
print("PLAN", json.dumps(dict(rounds=int(repeats), methods=methods)))
field = runs.gauge / "Em1Per_n1"
identity = digest(field)
print("GAUGE", identity)
prop = inputs(case)
before = hashes(prop)
print("INPUTS", before, flush=True)
scores = {m: [] for m in methods}
limit = float(os.getenv("BI_LIMIT_S", "inf"))
start = time.monotonic()
done = 0
for i in range(int(repeats)):
    if i and (time.monotonic() - start) * (i + 1) / i > limit:
        print("STOPPED after", i, "complete rounds: the next one might not fit in the job", flush=True)
        break
    order = methods if i % 2 == 0 else methods[::-1]
    for m in order:
        elapsed, retries = trial(case, m, i)
        assert math.isfinite(elapsed) and elapsed > 0
        scores[m].append(elapsed)
        print(
            "CHECKED",
            json.dumps(
                {
                    "mass": case,
                    "method": m,
                    "run": i,
                    "n": nr,
                    "fallbacks": retries,
                    "seconds": elapsed,
                }
            ),
            flush=True,
        )
    done = i + 1
assert before == hashes(prop) and identity == digest(field)
for m, values in scores.items():
    print("DIAGNOSTIC" if m.endswith("diag") else "MEDIAN", case, m, values, "seconds", statistics.median(values), flush=True)
print("CPU278 COMPLETE", case, nr, "rounds", done, flush=True)
