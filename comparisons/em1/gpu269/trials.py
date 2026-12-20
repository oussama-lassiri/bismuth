"""Frozen GPU269 visit orders and one-process launches. No submission here."""

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

MASSES = {"charm": "0.15", "light": "-0.33"}
FIELDS = ["0x526601", "0x526602"]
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


def schedule(phase):
    require(phase in ("rank", "smoke", "profile"), "phase")
    for k in range(1 if phase == "smoke" else 3):
        for f, field in enumerate(FIELDS[:1] if phase != "rank" else FIELDS):
            masses = list(MASSES)
            if (k + f) % 2:
                masses.reverse()
            for mass in masses:
                methods = [("CPU8", 16), ("GPU8", 16)]
                if mass == "charm":
                    methods.append(("FOLD8", 16))
                if mass == "light":
                    methods += [("GPU12", 16), ("GPU6", 16)]
                families = ["MG", "BiCGStab", "GCR"] if mass == "charm" else ["MG"]
                methods += [(s, w) for w in (1, 4, 16) for s in families]
                if phase == "profile":
                    methods = (
                        [("GPU8", 16), ("GPU6", 16), ("GPU12", 16)]
                        if mass == "light"
                        else [("GPU8", 16)]
                    )
                offset = k * len(methods) // 3
                methods = methods[offset:] + methods[:offset]
                if f:
                    methods.reverse()
                tag = ("P" if phase == "profile" else "R") + str(f) + mass[0] + str(k)
                for pos, (method, width) in enumerate(methods, 1):
                    yield {
                        "phase": phase,
                        "field": "0x526600" if phase == "smoke" else field,
                        "mass": mass,
                        "block": k,
                        "batch": tag,
                        "order": pos,
                        "method": method,
                        "width": width,
                    }


def launch(folder, name, engine, args):
    deadline = int(os.getenv("SLURM_JOB_END_TIME", "0"))
    if deadline and time.time() + 120 >= deadline:
        raise RuntimeError("allocation ending, INCOMPLETE")
    env = os.environ.copy()
    mpirun = []
    lib = Path("bin/lib269_clean.so")
    if engine == "profile":
        lib = Path("bin/lib269_profile.so")
    if engine == "paired_quda" or (engine == "slice" and args[3] in RIVAL.values()):
        lib = Path(env["QUDA_BUILD"]) / "lib/libquda.so"
        mpirun = ["mpirun", "-np", "1"]
        if not env.get("LOCAL_MPICH"):
            mpirun += ["--bind-to", "none", "env", "LD_LIBRARY_PATH=" + env["LD_LIBRARY_PATH"]]
    env["EXPECT_ENGINE"] = str(lib.resolve())
    env["QUDA_RESOURCE_PATH"] = str((folder / "tuning").resolve())
    env["QUDA_ENABLE_TUNING"] = (
        "0" if folder.name.startswith("smoke") or env.get("LOCAL_MPICH") else "1"
    )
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


def build_hashes():
    return {
        path: h
        for h, path in (
            line.split("  ", 1) for line in Path("build.sha256").read_text().splitlines()
        )
    }


def raw_samples(folder, row):
    path = folder / "{batch}-{method}-{width}.log".format(**row)
    lines = path.read_text(errors="replace").splitlines()
    require(lines.count("VISIT COMPLETE") == 1, "interrupted log")
    samples = records(lines, "DELIVERY ")
    cpu = [
        json.loads(line.split("errors=")[1])
        for line in lines
        if line.startswith("VERIFY workers=16 ")
    ]
    require(cpu == [s["cpu"] for s in samples], "verifier/log mismatch")
    return samples


def run_visit(folder, row):
    method = row["method"]
    tiny = row["phase"] == "smoke"
    pack, engine = "direct", "paired_quda"
    if method.startswith(("GPU", "FOLD")):
        pack, engine = "device", "profile" if row["phase"] == "profile" else "clean"
    if method == "CPU8":
        pack, engine = "parallel", "clean"
    args = [
        row["field"],
        8 if tiny else 24,
        MASSES[row["mass"]],
        row["batch"],
        2 if tiny else 8 * (row["block"] + 1),
        method,
        row["width"],
        "pinned",
        pack,
    ]
    lines = launch(folder, row["batch"] + "-" + method + "-" + str(row["width"]), engine, args)
    require(lines.count("VISIT COMPLETE") == 1, "incomplete visit")
    return records(lines, "DELIVERY ")
