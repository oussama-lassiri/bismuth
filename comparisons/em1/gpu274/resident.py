"""Local resident cross-check, 32x16^3 only. Real QUDA autotuning; no A100 inference."""

import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median

from slices import order, parse
from trials import MASSES, RIVAL, require, sha


def run(mass, replay=False):
    folder = Path("local16-" + mass)
    field = "0x526622"
    env = os.environ.copy()
    if not replay:
        (folder / "tuning").mkdir(parents=True)
    env.update(QUDA_RESOURCE_PATH=str((folder / "tuning").resolve()), QUDA_ENABLE_TUNING="1")
    refs, times = {}, {"DUET": [], RIVAL[mass]: []}
    with (folder / "table-checks.jsonl").open("r" if replay else "x") as results:
        for i, method in order(mass, False):
            name = f"{method}-{i}"
            log, report = folder / (name + ".log"), folder / (name + ".table")
            bi = method == "DUET"
            if not replay:
                e = env.copy()
                if bi:
                    e["LD_LIBRARY_PATH"] = (
                        str(Path("bin/duet").resolve()) + ":" + env["LD_LIBRARY_PATH"]
                    )
                    e["EXPECT_ENGINE"] = str(Path("bin/duet/lib269_clean.so").resolve())
                else:
                    e["EXPECT_ENGINE"] = str((Path(env["QUDA_BUILD"]) / "lib/libquda.so").resolve())
                code = ("GPU6" if mass == "charm" else "GPU12") if bi else method
                cmd = ([] if bi else ["mpirun", "-np", "1"]) + [
                    "bin/bench_openblas_slice",
                    field,
                    "16",
                    MASSES[mass],
                    code,
                    "audit" if i < 0 else "measure",
                    str(report),
                    "16",
                ]
                print("START", mass, name, flush=True)
                with log.open("x") as f:
                    subprocess.run(cmd, check=True, env=e, stdout=f, stderr=subprocess.STDOUT)
            lines = log.read_text(errors="replace").splitlines()
            stats = parse(lines, method, i < 0, mass)
            if not bi:
                tiles = [json.loads(l[5:]) for l in lines if l.startswith("TILE ")]
                require(tiles[-1]["tune_entries_after"] > 0, "missing tuning")
            if i < 0:
                refs[method] = report
            if replay:
                row = json.loads(next(results))
                require(row["name"] == name and row["stats"] == stats, "replay")
                require(set(row["diff"]) == set(refs), "references")
            else:
                diff = {
                    k: float(
                        subprocess.check_output(["bin/bench_openblas_compare", "32", p, report])
                    )
                    for k, p in refs.items()
                }
                row = {"name": name, "stats": stats, "diff": diff, "sha": sha(report)}
                print(json.dumps(row, allow_nan=False), file=results, flush=True)
            require(all(0 <= v <= 1e-8 for v in row["diff"].values()), "table")
            if i >= 0:
                times[method].append(stats["ms"] / 1000)
            print(mass, name, stats, max(row["diff"].values()), flush=True)
        if replay:
            require(not results.read(), "extra trials")
    ratios = [a / b for a, b in zip(times["DUET"], times[RIVAL[mass]])]
    print("LOCAL16", mass, times, ratios, median(ratios), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], "replay" in sys.argv)
