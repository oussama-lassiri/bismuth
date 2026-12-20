"""One fixed field and resident slice per mass. Charge teacher setup to each replay."""

import json
import math
import os
import re
import sys
from pathlib import Path
if not Path(__file__).with_name("paired.py").is_file():  # repository, not a staged kit
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paired import score

from slices import compare, parse
from trials import MASSES, launch, records, require, sha

fields = {8: "0x526600", 16: "0x526622", 24: "0x526601"}


def validate(lines, arm, audit, mass):
    require(arm in ("DUET", "REPLAY", "HALF" if mass == "charm" else "MG"), "unknown arm")
    if arm == "HALF":
        for key, count, value in [
            ("cuda_prec", 2, 8),
            ("cuda_prec_sloppy", 2, 2),
            ("cuda_prec_refinement_sloppy", 2, 2),
            ("clover_cuda_prec", 1, 8),
            ("clover_cuda_prec_sloppy", 1, 2),
            ("clover_cuda_prec_refinement_sloppy", 1, 2),
            ("reconstruct_sloppy", 1, 12),
            ("inv_type", 1, 1),
            ("num_src", 1, 16),
            ("tol", 1, "1e-10"),
            ("reliable_delta", 1, 0.1),
        ]:
            require(
                [l for l in lines if l.startswith(key + " = ")] == [f"{key} = {value}"] * count, key
            )
    if arm == "MG":
        # The first parameter dump is the multigrid setup, the last the actual solve.
        for key, expected in {
            "n_level": [2],
            "num_src": [1, 16],
            "inv_type": [2, 2],
            "cuda_prec": [8] * 3,
            "cuda_prec_sloppy": [4] * 3,
            "cuda_prec_refinement_sloppy": [4] * 3,
            "clover_cuda_prec": [8] * 2,
            "clover_cuda_prec_sloppy": [4] * 2,
            "clover_cuda_prec_refinement_sloppy": [4] * 2,
            "reconstruct_sloppy": [12],
            "tol": ["1e-10"] * 2,
            "reliable_delta": [0.1] * 2,
        }.items():
            require(
                [l for l in lines if l.startswith(key + " = ")]
                == [f"{key} = {v}" for v in expected],
                key,
            )
    stats = parse(lines, arm, audit, mass)
    tiles = records(lines, "TILE ")
    training = [line for line in lines if line.startswith("LEARNED ")]
    require(len(training) == int(arm == "REPLAY"), "teacher count")
    if arm in ("MG", "HALF"):
        stats.update(
            iters=sum(t["iter"][0] for t in tiles), worst=max(max(t["true_res"]) for t in tiles)
        )
        if not audit:
            require(
                all(t["tune_entries_before"] == tiles[0]["tune_entries_before"] for t in tiles),
                "changed tuning",
            )
            require(
                tiles[0]["tune_entries_before"] > 0
                and tiles[0]["tune_entries_before"] == tiles[-1]["tune_entries_after"],
                "cold or unstable",
            )
    else:
        require(all(0 < t["internal_ms"] < math.inf for t in tiles), "internal timer")
        stats.update(mv=sum(t["mv"] for t in tiles), worst=max(t["worst"] for t in tiles))
    if arm == "REPLAY":
        p = dict(s.split("=") for s in training[0].split()[1:])
        require(
            int(p["tiles"]) == 50 and int(p["retries"]) == 0 and 0 <= int(p["lane"]) < 16,
            "retry or tile count",
        )
        require(
            0 < float(p["train_ms"]) <= stats["ms"] and 0 <= float(p["residual"]) <= 3.1e-11,
            "training",
        )
        require(2 <= int(p["weights"]) <= 768 and int(p["weights"]) % 2 == 0, "degree")
        require(
            int(p["shifts"]) == stats["mv"] + sum(t["rst"] - 1 for t in tiles), "shift accounting"
        )
        stats.update(plan=p)
    return stats


def run(n, mode, mass):
    require(n in fields and mass in MASSES and mode in ("screen", "replay"), "GPU275: screen or replay only")
    root = Path("slice-" + mass)
    replay = mode == "replay"
    if not replay:
        if not os.getenv("SLURM_JOB_ID"):
            from upstream import check
            print("SCREEN_ONLY", check("quda", Path("QUDA_REVISION").read_text().strip(),
                                       str(Path(os.environ["QUDA_BUILD"]).parent / "quda")), flush=True)
        else:
            require(Path("upstream.txt").read_text().startswith("SCREEN_ONLY "), "missing preflight")
        (root / "tuning").mkdir(parents=True)
        if n == 16 and os.getenv("LOCAL_MPICH") and os.getenv("LOCAL_TUNE"):
            import shutil

            shutil.copyfile(os.environ["LOCAL_TUNE"], root / "tuning/tunecache.tsv")
    identity = {} if replay else {"field": sha(fields[n]), "basis": sha("basis" + str(n))}
    rival = "HALF" if mass == "charm" else "MG"
    arms = ["DUET", "REPLAY", rival]
    times = {arm: [] for arm in arms}
    refs = {}
    with (root / "results.jsonl").open("r" if replay else "x") as out:
        for i in range(-1, 3):
            for j in range(3):
                arm = arms[j if i < 0 else (i + j) % 3]
                name = f"{arm}-{i}"
                table = root / (name + ".table")
                if replay:
                    lines = (root / (name + ".log")).read_text(errors="replace").splitlines()
                else:
                    os.environ["CHARM_QUDA"] = "HALF" if mass == "charm" else "SINGLE"
                    code = (
                        ("BiCGStab" if mass == "charm" else "MG")
                        if arm == rival
                        else ("GPU6" if mass == "charm" else "GPU12")
                    )
                    args = [
                        fields[n],
                        n,
                        MASSES[mass],
                        code,
                        "audit" if i < 0 else "measure",
                        table,
                        n,
                    ]
                    lines = launch(
                        root, name, "slice", args, "base" if arm == rival else arm.lower()
                    )
                stats = validate(lines, arm, i < 0, mass)
                if i < 0:
                    refs[arm] = table
                if replay:
                    row = json.loads(next(out))
                    if not identity:
                        identity = {key: row[key] for key in ("basis", "field")}
                    require(
                        row["name"] == name
                        and row["stats"] == stats
                        and row["n"] == n
                        and row["mass"] == mass
                        and all(row[k] == v for k, v in identity.items())
                        and re.fullmatch("[a-f0-9]{64}", row["sha"]),
                        "identity",
                    )
                    errors = row["errors"]
                else:
                    require(table.stat().st_size == 2 * n * 800 * 800 * 16, "table size")
                    errors = {key: compare(n, ref, table) for key, ref in refs.items()}
                    row = dict(
                        name=name,
                        mass=mass,
                        n=n,
                        sha=sha(table),
                        errors=errors,
                        stats=stats,
                        **identity,
                    )
                    print(json.dumps(row, allow_nan=False), file=out, flush=True)
                require(
                    set(errors) == set(refs) and all(0 <= v <= 1e-8 for v in errors.values()),
                    "table",
                )
                print("CHECKED", name, stats, "table", max(errors.values()), flush=True)
                print("PROGRESS", 3 * (i + 1) + j + 1, "/ 12", mass, name, flush=True)
                if i >= 0:
                    times[arm].append(stats["ms"] / 1000)
                    if not replay:
                        table.unlink()
        if replay:
            require(not out.read(), "extra trials")
    if n in (8, 16):
        hashes = {
            name: digest
            for digest, name in (s.split() for s in Path("local.sha256").read_text().splitlines())
        }
        require(
            identity == {"field": hashes[fields[n]], "basis": hashes["basis" + str(n)]},
            "local inputs",
        )
    if n == 24:
        require(
            identity
            == {
                "basis": "80a65b551f8cd81c9ba5e06f7cbd9c3916923bb77f19e116b7a8964d77bde76f",
                "field": "e2a5704ddd571ba5583deecbc41696b1f2937f247f6033f2642f52d1859eb9c7",
            },
            "GPU269 inputs",
        )
    print("SCREEN_ONLY", mass, "synthetic; one QUDA control; not production or best-rival")
    print("SECONDS", mass, times)
    for a, b in [("REPLAY", "DUET"), ("REPLAY", rival), ("DUET", rival)]:
        field = identity["field"]
        rows = ((field, i, arm, t) for arm in (a, b) for i, t in enumerate(times[arm]))
        ratios, key, result = score(a, [b], [field], range(3), rows)
        print("SCREEN_ONLY", mass, "PAIRED", a, b, ratios[key], "median", result)
    print("COMPLETE", mass, 2 * n, n, identity)


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2], sys.argv[3])
