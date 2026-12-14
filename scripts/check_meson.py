"""Independent exact-integer fixture and component-wise 21 x 21 table check."""
import argparse
import math
from pathlib import Path
import struct
import subprocess
import tempfile


def compare(reference, actual, atol, rtol):
    if any(not math.isfinite(t) or t < 0 for t in (atol, rtol)):
        raise ValueError("tolerances must be finite and nonnegative")
    fmt = struct.Struct("<882d")
    want, got = [fmt.unpack(p.read_bytes()) for p in (reference, actual)]
    worst = 0.
    for index, (x, y) in enumerate(zip(want, got)):
        err = abs(y-x)
        if not math.isfinite(err) or err > atol + rtol*abs(x):
            j, i = divmod(index//2, 21)
            raise ValueError(f"sink {i}, source {j}, component {index%2}: {y} vs {x}")
        worst = max(worst, err)
    print(f"441 entries verified, maximum absolute component error {worst:g}")


def fixture(exe):
    # Expand Paired and Cross into full matrices independently of Bismuth.
    # All products and sums are exact integers below 2^53 in both components.
    n = 10
    h = n//2

    def matrix(dim, seed):
        return [[complex((seed+3*i+j*i)%7-3, (5*seed+i+2*j+seed*j)%11-5)
                 for j in range(dim)] for i in range(dim)]

    def mul(a, b):
        return [[sum(x*y for x, y in zip(row, col)) for col in zip(*b)] for row in a]

    def expanded(m, cross):
        def cell(i, j):
            if (i//h != j//h) != cross:
                return 0
            return (-1 if cross and i >= h else 1)*m[i%h][j%h]
        return [[cell(i, j) for j in range(n)] for i in range(n)]

    f, r = matrix(n, 2), matrix(n, 13)
    blocks = [matrix(h, seed+19) for seed in range(28)]
    weights = [[(seed*i+seed+i*i)%13-6 for i in range(n)] for seed in range(14)]

    def bank(side):
        diag = [[[v if i == j else 0 for j in range(n)] for i, v in enumerate(d)]
                for d in weights[side*7:side*7+7]]
        return diag + [expanded(m, q >= 7) for q, m in enumerate(blocks[side*14:side*14+14])]

    def write(file, z):
        file.write(struct.pack("<dd", z.real, z.imag))

    with tempfile.TemporaryDirectory() as tmp:
        data, ref, out = [Path(tmp)/s for s in ("input", "reference", "actual")]
        with data.open("wb") as stream:
            for m in [f, r, *blocks]:
                for col in zip(*m):
                    for z in col:
                        write(stream, z)
            for d in weights:
                stream.write(struct.pack(f"<{n}d", *d))
        with ref.open("wb") as stream:
            for b in bank(1):
                for a in bank(0):
                    product = mul(mul(mul(a, f), b), r)
                    write(stream, -sum(product[i][i] for i in range(n)))
        subprocess.run([exe.resolve(), "--meson", str(n), "2", out, data], check=True)
        compare(ref, out, 0., 0.)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("fixture").add_argument("executable", type=Path)
    cmd = modes.add_parser("compare")
    cmd.add_argument("reference", type=Path)
    cmd.add_argument("actual", type=Path)
    cmd.add_argument("--atol", type=float, required=True)
    cmd.add_argument("--rtol", type=float, required=True)
    args = parser.parse_args()
    if args.mode == "fixture":
        fixture(args.executable)
    else:
        compare(args.reference, args.actual, args.atol, args.rtol)
