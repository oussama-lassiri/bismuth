#!/usr/bin/env python3
"""Build a standalone Bismuth .so with the optional Netlib LAPACK compatibility layer."""

import argparse
import fcntl
import os
import re
from pathlib import Path
from shutil import copyfile
from subprocess import CalledProcessError, run

from compile_netlib import compile_netlib
from link import link


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("openblas", type=Path, help="local OpenBLAS 0.3.34 or 0.3.34.dev source")
    parser.add_argument("--abi", choices=["lp64", "ilp64"], default="lp64")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=3)
    parser.add_argument("--extended", action="store_true", help="include extended OpenBLAS BLAS")
    parser.add_argument("--numpy-abi", type=Path, help="read scipy_*64_ names from a NumPy wheel .so")
    args = parser.parse_args()
    if args.numpy_abi and not (args.abi == "ilp64" and args.extended):
        parser.error("--numpy-abi requires --abi ilp64 --extended")
    if args.numpy_abi:
        args.numpy_abi = args.numpy_abi.expanduser().resolve(strict=True)
    source = args.openblas.expanduser().resolve()
    version = source / "Makefile.rule"
    match = re.search(r"^VERSION\s*=\s*(0\.3\.34(?:\.dev)?)\s*$",
                      version.read_text() if version.is_file() else "", re.MULTILINE)
    if not match:
        parser.error(f"{source} is not an OpenBLAS 0.3.34 or 0.3.34.dev source directory")
    release = match[1] == "0.3.34"
    netlib = source / "lapack-netlib"
    repo = Path(__file__).resolve().parents[2]
    root = repo / "target/full-lapack"
    abi_directory = root / args.abi
    abi_directory.mkdir(parents=True, exist_ok=True)
    output = root / ("numpy-ilp64" if args.numpy_abi else args.abi)
    output.mkdir(parents=True, exist_ok=True)
    directory = (root if release else root / match[1]) / args.abi
    directory.mkdir(parents=True, exist_ok=True)
    with (abi_directory / ".build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        build(args, source, netlib, release, repo, directory, output)


def build(args, source, netlib, release, repo, directory, output):
    cc = os.environ.get("CC", "cc")
    fc = os.environ.get("FC", "gfortran")
    rustc = os.environ.get("RUSTC", "rustc")

    ilp64 = args.abi == "ilp64"
    objects = compile_netlib(netlib, directory, ilp64, args.jobs, cc, fc, release)
    flags = ["-O2", "-fPIC", "-std=c11"]
    if ilp64:
        flags.append("-DBISMUTH_ILP64")
    extra = []
    for name in ("complex_return", "character_abi", "bdsqr_rotation", "real_geev"):
        bridge = directory / f"{name}.o"
        bridge_src = Path(__file__).with_name(f"{name}.c")
        run([cc, *flags, "-c", bridge_src, "-o", bridge], check=True)
        extra.append(bridge)
    if args.extended:
        from extended import compile_extended
        extra.extend(compile_extended(source, directory, ilp64, fc, cc))
    rust = directory / "libbismuth-core.a"
    features = ["--cfg", 'feature="capi"']
    if ilp64:
        features += ["--cfg", 'feature="ilp64"']
    run([
        rustc, "--edition=2021", "--crate-name=bismuth", "--crate-type=staticlib",
        *features, "-O", "-C", "codegen-units=1", "-C", "lto=fat",
        "-C", "llvm-args=-align-all-functions=6", "-o", rust, "src/lib.rs",
    ], cwd=repo, check=True)

    copyfile(netlib / "LICENSE", output / "LICENSE.netlib")
    copyfile(netlib / "LAPACKE/LICENSE", output / "LICENSE.lapacke")
    copyfile(source / "LICENSE", output / "LICENSE.openblas")
    if args.extended and directory != output:
        name = "LICENSE.openblas-reference"
        copyfile(directory / name, output / name)
    headers = output / "include"
    headers.mkdir(exist_ok=True)
    for header in (netlib / "LAPACKE/include").glob("*.h"):
        copyfile(header, headers / header.name)
    copyfile(directory / "generated/lapacke_mangling.h", headers / "lapacke_mangling.h")
    link(directory, output / "libbismuth.so", rust, objects, extra, cc, args.numpy_abi)


if __name__ == "__main__":
    try:
        main()
    except CalledProcessError as error:
        raise SystemExit(f"{error.cmd[0]} failed with status {error.returncode}") from None
    except ValueError as error:
        raise SystemExit(error) from None
