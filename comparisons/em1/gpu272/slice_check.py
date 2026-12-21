import json
import math

from trials import require


def errors(line):
    e = json.loads(line.split("errors=")[1])
    require(len(e) == 16 and all(0 <= x < math.inf for x in e), "invalid CPU record")
    return max(e)


def rows(lines, prefix):
    return [s for s in lines if s.startswith(prefix)]


def check_slices(directory):
    log = (directory / "reverse.log").read_text().splitlines()
    checks = rows(log, "VERIFY workers=16 ")
    require(len(checks) == 100 and max(map(errors, checks)) <= 1e-10, "slice CPU checks")
    for t in [7, 8]:
        (slice_log,) = rows(log, f"SLICE {t} columns=800 worst_projection=")
        require(0 <= float(slice_log.split("=")[-1]) <= 1e-10, "independent projection")
    for line in rows(log, "TILE "):
        r = json.loads("{" + line.split(",", 1)[1] + "}")
        require(
            r["rc"] == r["switches"] == 0 and 0 <= r["worst"] <= 1e-10 and r["degree"] == 12,
            "bad tile",
        )
    require(
        [s.split(",")[0] for s in rows(log, "TILE ")]
        == [f"TILE {t} {j}" for t in (7, 8) for j in range(0, 800, 16)],
        "projection coverage",
    )
    rev = rows((directory / "conjugate.log").read_text().splitlines(), "REVERSE ")
    require(len(rev) == 2, "missing reverse")
    for t, line in zip([7, 8], rev):
        require(
            line.startswith(f"REVERSE start={t} columns=800 worst=")
            and 0 <= float(line.split()[3][6:]) <= 1e-8,
            "reverse error",
        )
    print("SLICE 1600 CPU columns; max", max(map(errors, checks)))
