"""GPU275 one-process launches. No submission here."""

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

MASSES = {"charm": "0.15", "light": "-0.33"}
RIVAL = {"charm": "BiCGStab", "light": "MG"}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def launch(folder, name, engine, args, variant="base"):
    deadline = int(os.getenv("SLURM_JOB_END_TIME", "0"))
    if deadline and time.time() + 120 >= deadline:
        raise RuntimeError("allocation ending, INCOMPLETE")
    env = os.environ.copy()
    mpirun = []
    lib = Path("bin/lib269_clean.so")
    if variant != "base":
        require(variant in ("duet", "replay") and engine in ("clean", "slice"), "variant")
        lib = Path("bin", variant, "lib269_clean.so")
        env["LD_LIBRARY_PATH"] = str(lib.parent.resolve()) + ":" + env["LD_LIBRARY_PATH"]
    if engine == "profile":
        lib = Path("bin/lib269_profile.so")
    if engine == "paired_quda" or (engine == "slice" and args[3] in RIVAL.values()):
        lib = Path(env["QUDA_BUILD"]) / "lib/libquda.so"
        mpirun = ["mpirun", "-np", "1"]
        if not env.get("LOCAL_MPICH"):
            mpirun += ["--bind-to", "none", "env", "LD_LIBRARY_PATH=" + env["LD_LIBRARY_PATH"]]
    env["EXPECT_ENGINE"] = str(lib.resolve())
    env["QUDA_RESOURCE_PATH"] = str((folder / "tuning").resolve())
    env["QUDA_ENABLE_TUNING"] = "0" if folder.name.startswith(("smoke", "test-")) else "1"
    exe = "bin/" + ("paired_quda" if engine == "paired_quda" else "bench_openblas_" + engine)
    path = folder / (name + ".log")
    print("START", folder, name, flush=True)
    with path.open("x") as log:
        proc = subprocess.run(
            mpirun + [exe, *map(str, args)],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    require(proc.returncode == 0, f"process failed; see {path}")
    return path.read_text(errors="replace").splitlines()


def records(lines, prefix):
    return [json.loads(s[len(prefix) :]) for s in lines if s.startswith(prefix)]
