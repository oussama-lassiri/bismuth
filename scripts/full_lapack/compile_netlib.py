"""Compile the Netlib source lists from OpenBLAS 0.3.34."""

import os
from concurrent.futures import ThreadPoolExecutor
from subprocess import check_output, run

from translations import translated_source


MANIFESTS = {
    # Use the unfiltered lists: OpenBLAS removes its own optimized routines.
    "SRC": (
        "SLASRC_O DLASRC_O DSLASRC_O CLASRC_O ZLASRC_O ZCLASRC_O "
        "SCLAUX_O DZLAUX_O ALLAUX_O DEPRECATED"
    ),
    "LAPACKE/src": "OBJ OBJ_S OBJ_D OBJ_C OBJ_Z DEPRECATED MATGEN",
    "LAPACKE/utils": "OBJ",
    "TESTING/MATGEN": "ALLOBJ",
}


def source_files(netlib, directory):
    make_tree = directory / "manifests"
    make_tree.mkdir(exist_ok=True)
    (make_tree / "make.inc").write_text(
        "C_LAPACK=1\nBUILD_SINGLE=1\nBUILD_DOUBLE=1\nBUILD_COMPLEX=1\n"
        "BUILD_COMPLEX16=1\nBUILD_DEPRECATED=1\nLAPACKE_WITH_TMG=1\n"
        "TIMER=INT_ETIME\nLAPACKLIB=unused.a\nLAPACKELIB=unused.a\nTMGLIB=unused.a\n"
    )
    sources = set()
    for subdir, variables in MANIFESTS.items():
        cwd = make_tree / subdir
        cwd.mkdir(parents=True, exist_ok=True)
        recipe = "bismuth-sources:\n\t@echo " + " ".join(
            f"$({variable})" for variable in variables.split()
        )
        manifest = netlib / subdir / "Makefile"
        names = check_output(
            ["make", "--no-print-directory", "-f", manifest, "-f", "-", "bismuth-sources"],
            input=recipe + "\n", text=True, cwd=cwd,
        )
        for name in names.split():
            path = (netlib / subdir / name).with_suffix(".c").resolve()
            if not path.is_file():
                raise FileNotFoundError(f"No translated Netlib C source: {path}")
            sources.add(path)
    return sorted(sources)


def compiler_stamp(directory, name, compiler, flags):
    flags_file = directory / name
    signature = repr([compiler, *flags, check_output([compiler, "--version"], text=True)])
    if not flags_file.exists() or flags_file.read_text() != signature:
        flags_file.write_text(signature)
    return flags_file


def compile_netlib(netlib, directory, ilp64, jobs, cc, fc, release):
    include = netlib / "LAPACKE/include"
    generated = directory / "generated"
    generated.mkdir(exist_ok=True)
    mangling = generated / "lapacke_mangling.h"
    template = (include / "lapacke_mangling_with_flags.h.in").read_bytes()
    existing = include / mangling.name
    if existing.exists() and existing.read_bytes() != template:
        raise ValueError(f"{existing} does not use the canonical LAPACK naming template")
    if not mangling.exists() or mangling.read_bytes() != template:
        mangling.write_bytes(template)
    flags = [
        "-O2", "-fPIC", "-fno-strict-aliasing", "-std=gnu11",
        "-DC_LAPACK", "-DHAVE_LAPACK_CONFIG_H", "-I", generated, "-I", include,
    ]
    if ilp64:
        flags.append("-DLAPACK_ILP64")
    sources = [p for p in source_files(netlib, directory)
               if p.name not in {"lsamen.c", "xerbla_array.c"}]
    flags_file = compiler_stamp(directory, "netlib-flags", cc, flags)
    headers = [flags_file, mangling, *include.glob("*.h")]
    headers_mtime = max(header.stat().st_mtime_ns for header in headers)

    # The release ships empty C files for these routines; the development
    # snapshot has proper translations. These Fortran objects need no runtime.
    commands = {".c": (cc, flags, headers_mtime)}
    if release:
        missing_c = {p.with_suffix(".c") for p in (netlib / "SRC").glob("?laqz?.f")}
        missing_c.update(p.with_suffix(".c") for p in (netlib / "INSTALL").glob("?roundup_lwork.f"))
        sources = [p.with_suffix(".f") if p in missing_c else p for p in sources]
        fflags = ["-O2", "-fPIC", "-frecursive"]
        if ilp64:
            fflags.append("-fdefault-integer-8")
        fortran_stamp = compiler_stamp(directory, "fortran-flags", fc, [*fflags, netlib])
        commands[".f"] = (fc, fflags, fortran_stamp.stat().st_mtime_ns)

    def compile_source(source):
        compiler, flags, deps_mtime = commands[source.suffix]
        suffix = ".f.o" if source.suffix == ".f" else ".o"
        obj = directory / "obj" / source.relative_to(netlib).with_suffix(suffix)
        patched = translated_source(source, generated)
        if patched != source:
            source = patched
            obj = obj.with_suffix(f".{patched.parent.name}.o")
        obj.parent.mkdir(parents=True, exist_ok=True)
        stamp = max(source.stat().st_mtime_ns, deps_mtime)
        if not obj.exists() or obj.stat().st_mtime_ns < stamp:
            temporary = obj.with_suffix(".tmp")
            run([compiler, *flags, "-c", source, "-o", temporary], check=True)
            os.replace(temporary, obj)
        return obj

    print(f"Preparing {len(sources)} Netlib objects in {directory}", flush=True)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(compile_source, sources))
