#!/usr/bin/env python3
"""Check standalone Linux LP64 and ILP64 builds against a NumPy OpenBLAS .so."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
GECXX = re.compile(r"(?:LAPACKE_[cdsz]gecxx(?:_work)?|[cdsz]gecxx_)")
EXTENDED = re.compile(r"(?:i?[qx][a-z0-9]+|[cz](?:sbmv|syr2|spr2)|[ds](?:cabs1|max|min))_")
PRIVATE = re.compile(r"__la_xisnan_MOD_.*")
SYSTEM = re.compile(
    r"linux-(?:vdso|gate)\.so\.\d+|ld-linux[^/]*\.so\.\d+|"
    r"lib(?:c|m|dl|rt|pthread|util|gcc_s)\.so(?:\.\d+)+"
)
CLEAN_ENV = {k: v for k, v in os.environ.items() if not k.startswith("LD_")} | {"LC_ALL": "C"}


def capture(*command):
    return subprocess.check_output(command, text=True, env=CLEAN_ENV)


def exports(library):
    return {line.split()[0].split("@")[0]
            for line in capture("nm", "-D", "--defined-only", "-P", library).splitlines()}


def reference_exports(library):
    names = {name.removeprefix("scipy_").removesuffix("64_") for name in exports(library)}
    if not {"dgemm_", "zggev_", "LAPACKE_dgesdd"} <= names:
        raise ValueError(f"{library}: not a supported NumPy/OpenBLAS symbol reference")
    return {name for name in names if not PRIVATE.fullmatch(name)}


def verify_dependencies(binary, library):
    bound = False
    for line in capture("ldd", binary).splitlines():
        # ldd displays either 'SONAME => /path (address)' or '/loader (address)'.
        entry = line.strip().rsplit(" (", 1)[0]
        name, arrow, location = entry.partition(" => ")
        if arrow and not Path(location).is_absolute():
            raise ValueError(f"{binary}: unresolved dependency: {line.strip()}")
        if arrow and Path(location).resolve() == library:
            bound = True
        elif not SYSTEM.fullmatch(Path(name).name):
            raise ValueError(f"{binary}: unexpected runtime dependency: {line.strip()}")
    if binary != library and not bound:
        raise ValueError(f"{binary}: did not resolve to {library}")


def numerical_tests(library, abi, headers, directory):
    include = headers or library.parent / "include"
    if not (include / "lapacke.h").is_file() or not (include / "lapack.h").is_file():
        raise ValueError(f"{include}: LAPACK headers missing; pass --headers")
    for case in ("lstsq", "pencil", "svd", "eigen", "complex", "qr"):
        source = ROOT / "tests" / f"abi_full_{case}.c"
        executable = directory / f"{source.stem}-{abi}"
        subprocess.run([
            os.environ.get("CC", "cc"), "-std=c11", "-Wall", "-Wextra", "-Werror",
            *(["-DLAPACK_ILP64"] if abi == "ilp64" else []),
            "-I", str(include), "-I", str(library.parent / "generated"), str(source),
            str(library), "-Xlinker", "-rpath", "-Xlinker", str(library.parent),
            "-Wl,-z,now", "-lm", "-o", str(executable),
        ], check=True, env=CLEAN_ENV)
        verify_dependencies(executable, library)
        subprocess.run([executable], check=True, env={**CLEAN_ENV, "LD_BIND_NOW": "1"}, timeout=30)
        modes = "Fortran" if case == "qr" else "Fortran, LAPACKE column-major and row-major"
        print(f"{abi}: {source.stem} passed ({modes})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="reference .so (scipy_ and 64_ normalized)")
    parser.add_argument("--build-dir", type=Path, default=ROOT / "target/full-lapack",
                        help="directory containing lp64/ and ilp64/ builds")
    parser.add_argument("--abi", choices=["lp64", "ilp64"], help="check only one ABI")
    parser.add_argument("--headers", type=Path, help="override each build's include/ directory")
    parser.add_argument("--gecxx", action="store_true", help="require the GECXX development exports")
    parser.add_argument("--extended", action="store_true", help="require extended precision/helpers")
    args = parser.parse_args()
    try:
        expected = reference_exports(args.reference.resolve(strict=True))
        required = {name for name in expected
                    if (args.gecxx or not GECXX.fullmatch(name))
                    and (args.extended or not EXTENDED.fullmatch(name))}
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error}\n")

    passed = True
    with tempfile.TemporaryDirectory(prefix="bismuth-abi-") as directory:
        for abi in (args.abi,) if args.abi else ("lp64", "ilp64"):
            try:
                library = (args.build_dir / abi / "libbismuth.so").resolve(strict=True)
                if library.samefile(args.reference):
                    raise ValueError("the library under test cannot be the reference")
                verify_dependencies(library, library)
                actual = exports(library)
                missing = required - actual
                private = {name for name in actual if PRIVATE.fullmatch(name)}
                if missing or private:
                    passed = False
                    if missing:
                        print(f"{abi}: {len(missing)} missing public exports: {', '.join(sorted(missing))}")
                    if private:
                        print(f"{abi}: leaked private Fortran exports: {', '.join(sorted(private))}")
                else:
                    print(f"{abi}: all {len(required)} required public exports found")
                numerical_tests(library, abi, args.headers, Path(directory))
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                print(f"{abi}: {error}")
                passed = False
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
