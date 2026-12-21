import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile


if not sys.platform.startswith("linux"):
    sys.exit(0)

library = Path(sys.argv[1]).resolve()
repo = Path(__file__).resolve().parents[1]
cpus = sorted(os.sched_getaffinity(0))[:2]
if len(cpus) < 2:
    print("Thread controls: skipped (fewer than two available CPUs)")
    sys.exit(0)

compiler = shlex.split(os.environ.get("CC", "cc"))
compiler += ["-std=c11", "-D_GNU_SOURCE", "-Wall", "-Wextra", "-Werror", f"-I{repo / 'include'}"]
if "--ilp64" in sys.argv[2:]:
    compiler.append("-DBISMUTH_ILP64")

with tempfile.TemporaryDirectory() as output:
    for source in ("abi_threads", "abi_threads_cancel"):
        binary = Path(output) / source
        subprocess.run(
            [*compiler, repo / "tests" / f"{source}.c", library,
             f"-Wl,-rpath,{library.parent}", "-pthread", "-o", binary],
            check=True,
        )
        subprocess.run(
            [binary],
            check=True,
            timeout=30,
            env={**os.environ, "OPENBLAS_NUM_THREADS": "2"},
            preexec_fn=lambda: os.sched_setaffinity(0, cpus),
        )

print("Thread controls: worker affinity, synchronous scheduling, reentry and GEMM cancellation passed")
