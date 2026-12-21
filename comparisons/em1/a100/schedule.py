"""Generate or check the predeclared A100 screen. No GPU or scheduler access."""
from collections import Counter
import csv
import sys

fields = ("0x526601", "0x526602")
widths = (1, 4, 16)
families = {"charm": ("MG", "BiCGStab", "GCR"), "light": ("MG",)}
header = ["phase", "field", "mass", "block", "batch_id", "order", "solver", "width", "memory", "pack"]


def rows():
    for k in range(3):
        for f, seed in enumerate(fields):
            masses = list(families)
            if (k + f) % 2:
                masses.reverse()
            for mass in masses:
                methods = [("Poly8", 16)]
                methods += [(solver, width) for width in widths for solver in families[mass]]
                offset = (k * len(methods)) // 3
                methods = methods[offset:] + methods[:offset]
                if f:
                    methods.reverse()
                for pos, (solver, width) in enumerate(methods, 1):
                    yield ["rank", seed, mass, k, f"R{f}{mass[0]}{k}", pos, solver,
                           width, "pinned", "parallel" if solver == "Poly8" else "direct"]
    # Balanced 4x4 order; diagnostics are never used to pick the ranked configuration.
    variants = [("pageable", "serial"), ("pageable", "parallel"),
                ("pinned", "serial"), ("pinned", "parallel")]
    for mass in families:
        for k in range(4):
            for pos, j in enumerate((0, 1, 3, 2), 1):
                yield ["diagnostic", fields[0], mass, k, f"D0{mass[0]}{k}", pos,
                       "Poly8", 16, *variants[(k+j) % 4]]


def check(plan):
    if plan != [list(map(str, row)) for row in rows()]:
        raise ValueError("Missing, changed or reordered trial")
    count = Counter(r[0] for r in plan)
    if count != {"rank": 84, "diagnostic": 32}:
        raise ValueError(count)
    if len({r[4] for r in plan}) != 20:
        raise ValueError("batch IDs")
    for mass in families:
        for k in range(3):
            sets = [[r[6:8] for r in plan if r[:4] == ["rank", seed, mass, str(k)]]
                    for seed in fields]
            if sets[0] != sets[1][::-1]:
                raise ValueError("unbalanced order")
    print("84 scored batches, 32 diagnostics; 20 input IDs; check actual hashes separately.")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows())
    else:
        with open(sys.argv[1], newline="") as src:
            reader = csv.reader(src)
            if next(reader) != header:
                raise ValueError("header")
            check(list(reader))
