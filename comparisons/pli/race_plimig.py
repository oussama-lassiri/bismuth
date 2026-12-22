"""Races Bismuth's section analysis against PLImig itself, on measured brain sections.

    python comparisons/pli/race_plimig.py --stages plimig_race --program PLImigPipeline --files folder [--rounds 5] name...

folder holds name_NTransmittance.h5 and name_Retardation.h5 (dataset /Image, float32) for every name. PLImig is
https://github.com/3d-pli/PLImig (tested: db4075d), built with its own release flags. plimig_race is plimig_race.cpp from
this folder, linked with PLImig's library: it calls the library in the order of PLImigPipeline and times every step.

The programs take turns. Bismuth uses the processor only, once with all threads and once with one. PLImig uses the graphics
card and all threads. It sleeps for a second whenever it opens a file to write; the race also runs it without these sleeps.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1] / "python"))
import bismuth_pli as bismuth  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--stages", type=Path)
parser.add_argument("--program", type=Path)
parser.add_argument("--files", type=Path, required=True)
parser.add_argument("--rounds", type=int, default=5)
parser.add_argument("--one", metavar="FILE", help=argparse.SUPPRESS)  # times the function in a process of its own
parser.add_argument("--json", type=Path)
parser.add_argument("names", nargs="+")
args = parser.parse_args()


def images(name):
    return [bismuth.read(args.files / f"{name}_{kind}.h5")[0].astype(np.float32) for kind in ("NTransmittance", "Retardation")]


if args.one:
    data, times = images(args.names[0]), []
    for _ in range(3):
        start = time.perf_counter()
        found = bismuth.section(*data)
        times.append(time.perf_counter() - start)
    Path(args.one).write_text(json.dumps({**found["levels"], "times": times}))
    raise SystemExit

log = []


def load():
    card = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return [os.getloadavg()[0], *map(int, card.split(","))]


def note(name, who, seconds, before):
    log.append({"section": name, "who": who, "seconds": seconds, "load": before})


def show(name, who, first):
    times = [e["seconds"] for e in log if (e["section"], e["who"]) == (name, who)]
    middle = statistics.median(times)
    print(f"  {who:44} {middle:8.3f} s  ({min(times):.3f} to {max(times):.3f}), {first / middle:.0f} times" if first else f"  {who:44} {middle:8.3f} s  ({min(times):.3f} to {max(times):.3f})")
    return middle


with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    (folder / "nosleep.c").write_text("unsigned sleep(unsigned s) { (void)s; return 0; }\n")
    subprocess.run(["gcc", "-shared", "-fPIC", "-o", folder / "nosleep.so", folder / "nosleep.c"], check=True)
    for name in args.names:
        data = images(name)
        for kind, image in zip("tr", data):
            image.tofile(folder / f"{name}.{kind}")
        ours, theirs = {}, {}
        for turn in range(args.rounds):
            if args.stages:
                before = load()
                out = folder / "theirs"
                subprocess.run([args.stages, folder / f"{name}.t", folder / f"{name}.r", *map(str, data[0].shape), out, "2"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                # The first pass also starts the graphics card, so only the second counts.
                for line in Path(f"{out}.times").read_text().splitlines():
                    run, stage, *rest = line.split()
                    if run == "1" and stage != "value":
                        note(name, "PLImig, in memory" if stage == "total" else f"PLImig stage {stage}", float(rest[0]), before)
                    if stage == "value":
                        theirs[turn, run] = dict(zip(rest[::2], map(float, rest[1::2])))
                for threads in ("", "1"):
                    before = load()
                    env = {**os.environ, **({"BISMUTH_NUM_THREADS": threads} if threads else {})}
                    subprocess.run([sys.executable, __file__, "--files", args.files, "--one", folder / "ours.json", name], check=True, env=env)
                    ours = json.loads((folder / "ours.json").read_text())
                    note(name, f"Bismuth, in memory, {'1 thread' if threads else 'all threads'}", statistics.median(ours["times"]), before)
            if args.program:
                files = ["--itra", args.files / f"{name}_NTransmittance.h5", "--iret", args.files / f"{name}_Retardation.h5", "-o"]
                for who, command, env in (("PLImig, program", [args.program], {}), ("PLImig, program without its sleeps", [args.program], {"LD_PRELOAD": str(folder / "nosleep.so")}),
                                          ("Bismuth, program", [sys.executable, bismuth.__file__], {}), ("Bismuth, program, 1 thread", [sys.executable, bismuth.__file__], {"BISMUTH_NUM_THREADS": "1"})):
                    with tempfile.TemporaryDirectory(dir=folder) as out:
                        before = load()
                        start = time.perf_counter()
                        subprocess.run([*command, *files, out], check=True, env={**os.environ, **env}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                        note(name, who, time.perf_counter() - start, before)
        print(f"{name}: {data[0].shape[0]} x {data[0].shape[1]} pixels")
        for group in ("in memory", "program"):
            first = None
            for who in dict.fromkeys(e["who"] for e in log if e["section"] == name and group in e["who"]):
                middle = show(name, who, first)
                if "PLImig" in who:
                    first = middle
        for who in dict.fromkeys(e["who"] for e in log if e["section"] == name and "stage" in e["who"]):
            show(name, who, None)
        if ours:
            print("  Bismuth levels:", *(f"{k} {ours[k]:.6g}" for k in bismuth.LEVELS))
            for key in next(iter(theirs.values())):
                values = [v[key] for v in theirs.values()]
                print(f"  PLImig {key}: {min(values):.6g}" + (f" to {max(values):.6g} in {len(values)} runs" if min(values) < max(values) else ""))
if args.json:
    args.json.write_text(json.dumps(log, indent=1))
print("machine: load average %.1f to %.1f, graphics card used by others up to %d%%" % (min(e["load"][0] for e in log), max(e["load"][0] for e in log), max(e["load"][1] for e in log)))
