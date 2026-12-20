import json
import os
import re
import subprocess as sp
import time
from pathlib import Path

kit = Path(__file__).resolve().parent
root = Path.cwd()
mode = os.environ["BI_SIZE"]
local = mode != "cluster"
nr = int(os.getenv("BI_RHS", "16"))
pair = Path(os.environ["BI_PAIR"]).resolve()
gauge = pair / "cnfg"
count = 8 if local else 64
blocks = "4 4 4 4" if mode == "small" else "6 6 4 4"
masses = {"charm": "0.15", "light": "-0.33", "em1": str(0.5 / 0.13270 - 4.0)}


def run(command, folder, log, env=None):
    with (folder / log).open("w") as f:
        p = sp.run(
            command, check=False, cwd=folder, stdout=f, stderr=sp.STDOUT, env=env
        )
    if p.returncode:
        print((folder / log).read_text()[-1600:])
        for file in (folder / "log").glob("*.log"):
            print(file.read_text()[-1100:])
        p.check_returncode()
    return (folder / log).read_text()


def rival(
    mass, name, ncy=5, ns=0, generate=False, block=blocks, external=False
):
    folder = root / name
    folder.mkdir()
    for sub in ["log", "prop"]:
        (folder / sub).mkdir()
    (folder / "cnfg").symlink_to(gauge)
    if not generate:
        (folder / "inputs").symlink_to(pair / mass / "prop")
    text = (kit / "template.in").read_text()
    if mass == "light":
        text = text.replace("0.12048192771084337", "0.13623978201634878")
    if mass == "em1":
        text = text.replace("0.12048192771084337", "0.13270")
    text = text.replace(
        "csw          1.769", "csw          " + os.getenv("BI_CSW", "1.769")
    )
    if mode != "small":
        text = text.replace("x0           5", "x0           16")
    text = (
        text.replace("nsrc         3", f"nsrc         {nr}")
        .replace("ncy          5", f"ncy          {ncy}")
        .replace("4 4 4 4", block)
    )
    solver = root / "openQCD-2.4.3/main/ms4"
    if ns:
        text = text.replace("SAP_GCR", "DFL_SAP_GCR")
        text += f"""
[Deflation subspace]
bs           {block}
Ns           {ns}

[Deflation projection]
nkv          16
nmx          64
res          1.0e-2
nmx_gcr      24
res_gcr      1.0e-2

[Deflation subspace generation]
kappa        0.13635
mu           0.005
ninv         10
nmr          4
ncy          4
"""
    (folder / "ms4.in").write_text(text)
    env = os.environ.copy()
    env.pop("BI_GENERATE", None)
    env.pop("CHECK_DELIVERED", None)
    if external:
        assert not generate and not ns
        env["CHECK_DELIVERED"] = "1"
    if generate:
        env["BI_GENERATE"] = "1"
    mp = ["mpirun", "-np", str(count)]
    if local and os.getenv("BI_MPICH_PIN") == "1":
        mask = sorted(os.sched_getaffinity(0))
        assert len(mask) == count
        mp += ["-bind-to", "user:" + ",".join(map(str, mask))]
    if not local:
        mp += ["--bind-to", "core", "--map-by", "core"]
    start = time.monotonic()
    run([*mp, str(solver), "-i", "ms4.in"], folder, "mpi.log", env)
    wall = time.monotonic() - start
    log = next((folder / "log").glob("*.ms4.log")).read_text()

    if external:
        rows = re.findall(r"^EXTERNAL (\d+) (\S+)", log, re.MULTILINE)
        assert [int(j) for j, _ in rows] == list(range(nr))
        errors = [float(value) for _, value in rows]
        assert all(0 <= value <= 1e-10 for value in errors)
        print(f"OPENQCD_CHECK {name} n={nr} worst={max(errors):.10e}", flush=True)
        return

    def read(label):
        return float(re.search("^" + label + " (\\S+)", log, re.MULTILINE).group(1))

    result = {
        "process_wall_s": wall,
        "name": name,
        "mass": mass,
        "n": nr,
        "cycles": ncy,
        "ns": ns,
        "blocks": block,
        "setup_s": read("BI_SETUP") if ns else 0.0,
        "solve_s": read("BI_SOLVE"),
    }
    if not result["solve_s"] > 0 or not result["setup_s"] >= 0:
        raise ValueError(result)
    if "BI_PEAK_SUM_KIB " in log or not local:
        result["peak_sum_kib"] = int(read("BI_PEAK_SUM_KIB"))
        if result["peak_sum_kib"] <= 0:
            raise ValueError("missing rank memory")
    print(
        "STATUS", *[line for line in log.splitlines() if "status =" in line], flush=True
    )
    if not generate:
        for i in range(nr, 2 * nr):
            f = f"Em1Per_n1.s{i}"
            (folder / "prop" / f).symlink_to(pair / mass / "prop" / f)
    if not (root / "bench_openblas").is_file():
        raise FileNotFoundError("missing independent checker")
    if nr > 0:
        check = run(
            [str(root / "bench_openblas"), "verify", masses[mass], str(nr)],
            folder,
            "verify.log",
        )
        assert "VERIFIED" in check
        result.update(verified=check.strip().splitlines()[-1])
    print("RIVAL", json.dumps(result), flush=True)
    return result
