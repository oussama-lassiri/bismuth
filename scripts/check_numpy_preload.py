#!/usr/bin/env python3
"""Verify an installed ILP64 NumPy wheel really uses Bismuth through LD_PRELOAD."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys


CORE = "_multiarray_umath"
LINALG = "_umath_linalg"
BINDING = re.compile(r"binding file (.*?) \[\d+\] to (.*?) \[\d+\]: [^`]*`(scipy_\w+64_)'")


def workload():
    import numpy as np

    rng = np.random.default_rng(42)
    for dtype in map(np.dtype, ("float32", "float64", "complex64", "complex128")):
        def matrix(rows, cols):
            result = rng.normal(size=(rows, cols))
            if dtype.kind == "c":
                result = result + 1j * rng.normal(size=result.shape)
            return result.astype(dtype)

        def product(a, b):
            return np.einsum("ik,kj->ij", a, b, optimize=False)

        def check(name, actual, expected):
            tolerance = 100 * np.finfo(dtype).eps
            np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance,
                                       equal_nan=False, err_msg=f"{dtype} {name}")

        eye = np.eye(8, dtype=dtype)
        a = matrix(8, 8) + 10 * eye
        x = matrix(8, 3)
        rhs = product(a, x)
        check("BLAS GEMM", a @ x, rhs)
        check("solve", np.linalg.solve(a, rhs), x)
        tall = matrix(16, 8)
        y = product(tall, x)
        fit, _, rank, _ = np.linalg.lstsq(tall, y, rcond=None)
        check("least squares", fit, x)
        if rank != 8:
            raise AssertionError(f"{dtype} least squares: rank {rank}, expected 8")

        q, r = np.linalg.qr(tall)
        check("QR reconstruction", product(q, r), tall)
        check("QR orthogonality", product(q.conj().T, q), eye)

        u, s, vh = np.linalg.svd(tall, full_matrices=False)
        check("SVD reconstruction", product(u * s, vh), tall)
        check("SVD right orthogonality", product(vh, vh.conj().T), eye)

        h = product(tall.conj().T, tall) + eye
        l = np.linalg.cholesky(h)
        check("Cholesky reconstruction", product(l, l.conj().T), h)
        values, vectors = np.linalg.eig(a)
        check("eig residual", product(a, vectors), vectors * values)
        values, vectors = np.linalg.eigh(h)
        check("eigh residual", product(h, vectors), vectors * values)
        check("eigh orthogonality", product(vectors.conj().T, vectors), eye)
    print(f"NumPy {np.__version__}: BLAS and LAPACK residuals passed in all four dtypes")


def check_bindings(trace, library):
    seen = {CORE: set(), LINALG: set()}
    modules = {}
    wrong = []
    for module, provider, symbol in BINDING.findall(trace):
        source = Path(module).name.split(".", 1)[0]
        if source not in seen:
            continue
        modules[source] = module
        seen[source].add(symbol)
        if Path(provider).resolve() != library:
            wrong.append(f"{source}: {symbol} bound to {provider}")
    for source, bound in seen.items():
        if not bound:
            raise SystemExit(f"{source} has no scipy_*64_ bindings; use a prefixed ILP64 NumPy wheel")
        # Inspect the loaded wheel extensions, never the wheel's BLAS library.
        imports = subprocess.check_output(
            ["nm", "-D", "--undefined-only", "--format=posix", modules[source]], text=True,
        )
        required = {name.split("@", 1)[0] for name, *_ in map(str.split, imports.splitlines())
                    if name.startswith("scipy_") and name.split("@", 1)[0].endswith("64_")}
        if missing := required - bound:
            raise SystemExit(f"{source} missing ILP64 bindings: {', '.join(sorted(missing))}")
    if wrong:
        raise SystemExit(f"{len(wrong)} NumPy bindings did not resolve to Bismuth:\n" + "\n".join(wrong[:8]))
    print(f"All {sum(map(len, seen.values()))} NumPy scipy_*64_ bindings resolved to Bismuth")


def main():
    script = Path(__file__).resolve()
    default = script.parents[1] / "target/full-lapack/numpy-ilp64/libbismuth.so"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path, nargs="?", default=default)
    library = parser.parse_args().library.resolve()
    if not library.is_file():
        parser.error(f"shared library not found: {library}")
    env = dict(os.environ, LD_PRELOAD=str(library), LD_DEBUG="bindings",
               LD_BIND_NOW="1", LC_ALL="C", OPENBLAS_NUM_THREADS="2")
    env.pop("LD_DEBUG_OUTPUT", None)
    result = subprocess.run([sys.executable, "-B", str(script), "--workload"],
                            env=env, capture_output=True, text=True, timeout=60)
    if result.returncode:
        diagnostics = [line for line in result.stderr.splitlines() if not re.match(r"^\s*\d+:\s", line)]
        raise SystemExit(f"NumPy workload failed ({result.returncode}):\n" + "\n".join(diagnostics[-25:]))
    check_bindings(result.stderr, library)
    print(result.stdout.strip())


if __name__ == "__main__":
    if sys.argv[1:] == ["--workload"]:
        workload()
    else:
        main()
