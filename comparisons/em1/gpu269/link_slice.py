"""Use the same MPI / QUDA flags and runtime as the original invert_test."""

import os
import shlex
import subprocess
import sys
from pathlib import Path

tests = Path(sys.argv[1]).resolve() / "tests"
base = tests / "CMakeFiles/invert_test.dir"
flags = [
    part
    for row in (base / "flags.make").read_text().splitlines()
    if row.startswith("CXX_")
    for part in shlex.split(row.split(" =", 1)[1])
]
link = shlex.split((base / "link.txt").read_text())
obj = "CMakeFiles/invert_test.dir/invert_test.cpp.o"
if link.count(obj) != 1 or link[link.index("-o") + 1] != "invert_test":
    raise ValueError("unrecognized QUDA build")
out = Path("bin").resolve()
# Buffer-like device spans: preserve width checks, output status, and timing logic.
original = Path("base/rival.hpp").read_text()
signature = "Results run(Buffer &b, Buffer &x)"
assert original.count(signature) == 1
original = original.replace(
    "solver.preconditioner = newMultigridQuda(&mg);",
    "for (int i=0;i<mg_levels;++i) mg.verbosity[i]=QUDA_SILENT;\n"
    "            solver.preconditioner = newMultigridQuda(&mg);",
)
(out / "device_rival.hpp").write_text(
    original.replace(signature, "template<class T> Results run(T &b, T &x)")
)
link[link.index(obj)] = str(out / "slice.o")
link[link.index("-o") + 1] = str(out / "bench_openblas_slice")
link = [s for s in link if not s.startswith("-Wl,--dependency-file=")]
for cmd in (
    [
        link[0],
        *flags,
        "-fopenmp",
        "-I" + str(Path("base").resolve()),
        "-I" + str(out),
        "-c",
        str(Path("slice.cpp").resolve()),
        "-o",
        str(out / "slice.o"),
    ],
    [
        *link,
        str(out / "bi.a"),
        "-L" + str(out),
        "-l269_clean",
        "-lprojection",
        "-fopenmp",
        "-l:libcrypto.so.3",
        "-lpthread",
        "-ldl",
        "-L" + str(Path(os.environ["EBROOTCUDA"]) / "lib64"),
        "-lcublas",
    ],
):
    print(cmd, flush=True)
    subprocess.run(cmd, cwd=tests, check=True)
