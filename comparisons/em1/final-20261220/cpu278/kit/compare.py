"""One synchronized solve with one or two pinned teams. Nothing is submitted from here."""

import json
import os
import subprocess as sp
import sys
import tempfile
import time
from pathlib import Path

from runs import count, local, masses, nr, pair, root

# method: (teams, pairs of steps per pass through memory)
DUET = {"duet": (1, 1), "duet-d2": (1, 2), "duet-2t": (2, 1), "duet-2t-d2": (2, 2)}


def place(cpu):
    path = Path(f"/sys/devices/system/cpu/cpu{cpu}")
    nodes = sorted(path.glob("node[0-9]*"))
    package = int((path / "topology/physical_package_id").read_text())
    return package, int(nodes[0].name[4:]) if nodes else -1, cpu


def run(case, method, round_no):
    cpus = sorted(os.sched_getaffinity(0), key=place)
    if len(cpus) != count:
        raise ValueError(f"expected {count} CPUs, got {cpus}")
    teams, depth = DUET[method]
    each = count // teams
    masks = [cpus[k * each : (k + 1) * each] for k in range(teams)]
    if not local and teams == 2 and any(len({place(i)[0] for i in m}) != 1 for m in masks):
        raise ValueError("a team would cross sockets")
    n = nr // teams
    if n % 8:
        raise ValueError("inputs must come in groups of eight")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        env = dict(os.environ, BI_SYNC=tmp)
        procs = []
        start = time.monotonic()
        try:
            for k, mask in enumerate(masks):
                first = (k + round_no) % teams * n
                cmd = ["taskset", "-c", ",".join(map(str, mask)), str(root / "bench_openblas")]
                cmd += ["duet", masses[case], str(nr), str(first), str(n), str(depth)]
                procs.append(sp.Popen(cmd, cwd=pair / case, stdout=sp.PIPE, text=True, env=env))
            while not all((folder / str(k * n)).exists() for k in range(teams)):
                if any(p.poll() is not None for p in procs) or time.monotonic() - start > 300:
                    raise RuntimeError("a team did not reach the common start")
                time.sleep(0.01)
            (folder / "go").touch()
            rows = []
            for p, mask in zip(procs, masks):
                out = p.communicate()[0].strip()
                if p.returncode or not out.startswith("RESULT "):
                    raise RuntimeError(out)
                row = dict(item.split("=", 1) for item in out.split()[1:])
                assert row["action"] == "duet" and int(row["n"]) == n
                assert int(row["cpus"]) == each and int(row["depth"]) == depth
                assert 0 <= float(row["worst"]) <= 1e-10
                assert 0 < float(row["build_s"]) < float(row["solve_s"]) < float("inf")
                rows.append(row)
            assert sorted(int(row["start"]) for row in rows) == list(range(0, nr, n))
            wall = time.monotonic() - start
        finally:
            for p in procs:
                if p.poll() is None:
                    p.terminate()
                p.wait()
    # All of Bismuth's own preparation counts: the matrix (common_s) and the solver's copies.
    slow = max(rows, key=lambda r: float(r["common_s"]) + float(r["solve_s"]))
    common = float(slow["common_s"])
    result = {
        "case": case, "method": method, "run": round_no, "n": nr, "rows": rows, "wall": wall,
        "solve": common + float(slow["solve_s"]), "build": common + float(slow["build_s"]),
    }
    print("PAIR", json.dumps(result), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]))
