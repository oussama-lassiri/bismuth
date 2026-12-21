"""One private process per visit. Never select a binary by timing result."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

from roster import BISMUTH

MASSES = {"charm": "0.15", "light": "-0.33"}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def records(lines, prefix):
    return [json.loads(s[len(prefix) :]) for s in lines if s.startswith(prefix)]


def launch(log, args, arm, config, smoke):
    env = os.environ.copy()
    cache = log.parent / "cache"
    cache.mkdir(exist_ok=True)
    env.update(
        QUDA_RESOURCE_PATH=str(cache.resolve()),
        QUDA_ENABLE_TUNING="0" if smoke else "1",
        RIVAL_SETTINGS=config.settings(),
    )
    command = []
    if arm in BISMUTH:
        lib = Path("bin") / ("" if arm == "GPU8" else arm.lower()) / "lib269_clean.so"
        env["LD_LIBRARY_PATH"] = str(lib.parent.resolve()) + ":" + env["LD_LIBRARY_PATH"]
    else:
        lib = Path(env["QUDA_BUILD"]) / "lib/libquda.so"
        command = ["mpirun", "-np", "1"]
        if not env.get("LOCAL_MPICH"):
            command += ["--bind-to", "none", "env", "LD_LIBRARY_PATH=" + env["LD_LIBRARY_PATH"]]
    env["EXPECT_ENGINE"] = str(lib.resolve())
    with log.open("x") as f:
        result = subprocess.run(
            command + ["bin/bench_openblas_slice", *map(str, args)],
            check=False,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    require(result.returncode == 0, f"process failed; inspect {log}")


def compare(n, ref, table):
    error = float(subprocess.check_output(["bin/bench_openblas_compare", str(2 * n), ref, table]))
    require(0 <= error <= 1e-8, "column error")
    return error
