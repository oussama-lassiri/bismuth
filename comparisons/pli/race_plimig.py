"""Races Bismuth's section analysis against PLImig itself, on measured brain sections.

    python comparisons/pli/race_plimig.py --stages plimig_race --program PLImigPipeline --files folder [--rounds 5] name...

folder holds name_NTransmittance.h5 and name_Retardation.h5 (dataset /Image, float32) for every name. PLImig is
https://github.com/3d-pli/PLImig (tested: db4075d), built with its own release flags. plimig_race is plimig_race.cpp from
this folder, linked with PLImig's library: it calls the library in the order of PLImigPipeline and times every step.

Afterwards it says how far the results are apart. The programs take turns. Bismuth uses the processor only, once with all threads and once with one. PLImig uses the graphics
card and all threads. It sleeps for a second whenever it opens a file to write; the race also runs it without these sleeps.

The race measures how much of the processor other programs use during every run. With --quiet, a run starts only when they
use at most that many cores, and is thrown away and done again if they used more during it, whichever program it was.
"""
import argparse
import json
import os
import resource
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
parser.add_argument("--quiet", type=float, metavar="CORES")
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

log, disturbed = [], []


def used():
    """Seconds of processor time used by everything on this machine, and by the programs this one has run."""
    own = resource.getrusage(resource.RUSAGE_CHILDREN)
    user, nice, system, _, _, *rest = map(int, Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:9])
    return (user + nice + system + sum(rest)) / os.sysconf("SC_CLK_TCK"), own.ru_utime + own.ru_stime


def run(name, who, command, env=None):
    """Runs a program, again if others disturbed it; its seconds and how many cores the others used."""
    while True:
        while args.quiet is not None:
            before = used()[0]
            time.sleep(1)
            if used()[0] - before <= args.quiet:
                break
            time.sleep(4)
        card = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        all_before, own_before = used()
        start = time.perf_counter()
        subprocess.run(command, check=True, env={**os.environ, **(env or {})}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        seconds = time.perf_counter() - start
        everything, own = used()
        others = max(0.0, everything - all_before - (own - own_before)) / seconds
        if args.quiet is None or (others <= args.quiet and int(card) < 5):
            return seconds, {"cores": others, "card": int(card)}
        disturbed.append((name, who, others))


def note(name, who, seconds, others):
    log.append({"section": name, "who": who, "seconds": seconds, "others": others})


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
                out = folder / "theirs"
                _, others = run(name, "PLImig, in memory", [args.stages, folder / f"{name}.t", folder / f"{name}.r", *map(str, data[0].shape), out, "2"])
                # The first pass also starts the graphics card, so only the second counts.
                for line in Path(f"{out}.times").read_text().splitlines():
                    which, stage, *rest = line.split()
                    if which == "1" and stage != "value":
                        note(name, "PLImig, in memory" if stage == "total" else f"PLImig stage {stage}", float(rest[0]), others)
                    if stage == "value":
                        theirs[turn, which] = dict(zip(rest[::2], map(float, rest[1::2])))
                for who, env in (("all threads", {}), ("1 thread", {"BISMUTH_NUM_THREADS": "1"})):
                    who = f"Bismuth, in memory, {who}"
                    _, others = run(name, who, [sys.executable, __file__, "--files", args.files, "--one", folder / "ours.json", name], env)
                    ours = json.loads((folder / "ours.json").read_text())
                    note(name, who, statistics.median(ours["times"]), others)
            if args.program:
                files = ["--itra", args.files / f"{name}_NTransmittance.h5", "--iret", args.files / f"{name}_Retardation.h5", "-o"]
                for who, command, env in (("PLImig, program", [args.program], {}), ("PLImig, program without its sleeps", [args.program], {"LD_PRELOAD": str(folder / "nosleep.so")}),
                                          ("Bismuth, program", [sys.executable, bismuth.__file__], {}), ("Bismuth, program, 1 thread", [sys.executable, bismuth.__file__], {"BISMUTH_NUM_THREADS": "1"})):
                    with tempfile.TemporaryDirectory(dir=folder) as out:
                        note(name, who, *run(name, who, [*command, *files, out], env))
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
        if args.stages:
            mine = bismuth.section(*data)
            read = lambda kind, type=np.float32: np.fromfile(folder / f"theirs.{kind}", type).reshape(data[0].shape)  # noqa: E731
            mask, inclination, maps = read("mask", np.uint8), np.abs(read("inclination") - mine["inclination"]), [read(f"probability{k}") for k in range(2)]
            apart, glass, tissue = mask != mine["mask"], (mask == 0) | (mine["mask"] == 0), (mask > 0) & (mine["mask"] > 0)
            gray, white = ((mask == c) & (mine["mask"] == c) for c in (100, 200))
            print(f"  masks differ in {apart.mean():.3%} of the pixels: {(apart & glass).mean():.3%} between glass and tissue, {(apart & ~glass).mean():.3%} between gray and white")
            print(f"  myelin map differs by {np.abs(maps[0] - mine['probability'])[tissue].mean():.5f} on average, between two passes of PLImig by {np.abs(maps[0] - maps[1])[tissue].mean():.5f}")
            print(f"  inclination differs by {np.median(inclination[gray]):.2f} degrees in gray and {np.median(inclination[white]):.2f} in white matter (medians)")
if args.json:
    args.json.write_text(json.dumps(log, indent=1))
print("other programs used %.1f cores on average, at most %.1f; %d disturbed runs were repeated" % (
    statistics.mean(e["others"]["cores"] for e in log), max(e["others"]["cores"] for e in log), len(disturbed)))
