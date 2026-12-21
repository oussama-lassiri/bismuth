"""Build the OpenBLAS extended Fortran ABI without an OpenBLAS runtime."""

from pathlib import Path
from shutil import copyfile
from subprocess import check_output, run

from extended_reference import adapt_reference


REAL = """
axpy copy dot gbmv gemm gemv ger rot rotm rotmg sbmv spmv spr2 spr swap
symm symv syr2 syr2k syr syrk tbmv tbsv tpmv tpsv trmm trmv trsm trsv
"""
COMPLEX = """
axpy axpyc copy dotc dotu gbmv gemm gemm3m gemv gerc geru hbmv hemm hemm3m
hemv her2 her2k her herk hpmv hpr2 hpr sbmv spmv spr2 spr swap symm symm3m
symv syr2 syr2k syr syrk tbmv tbsv tpmv tpsv trmm trmv trsm trsv
"""
STANDARD = "csbmv cspr2 csyr2 zsbmv zspr2 zsyr2"


def compile_extended(source, directory, ilp64, fc, cc):
    """Return PIC objects for the x86-64 SysV extended BLAS exports."""
    target = check_output([fc, "-dumpmachine"], text=True).strip()
    version = check_output([fc, "--version"], text=True)
    if not (target.startswith("x86_64-") and "linux" in target and "GNU Fortran" in version):
        raise RuntimeError("Extended BLAS requires GNU Fortran targeting x86-64 Linux")

    reference = source / "reference"
    generated = directory / "generated" / "extended"
    generated.mkdir(parents=True, exist_ok=True)
    output = directory / "obj" / "extended"
    output.mkdir(parents=True, exist_ok=True)
    objects = []
    flags = ["-O2", "-fPIC", "-std=legacy", "-ffixed-line-length-none"]
    if ilp64:
        flags.append("-fdefault-integer-8")
    routines = [
        *((f"d{name}f", f"q{name}", True) for name in REAL.split()),
        *((f"z{name}f", f"x{name}", True) for name in COMPLEX.split()),
        ("zdrotf", "xqrot", True),
        *((f"{name}f", name, False) for name in STANDARD.split()),
    ]
    for original, name, promote in routines:
        src = generated / f"{name}.f"
        obj = output / f"{name}.o"
        src.write_text(adapt_reference((reference / f"{original}.f").read_text(),
                                       original, name, promote))
        precision = ["-freal-8-real-10"] if promote else []
        run([fc, *flags, *precision, "-c", src, "-o", obj], check=True)
        objects.append(obj)

    c_flags = ["-O2", "-fPIC", "-std=c11"]
    if ilp64:
        c_flags.append("-DBISMUTH_ILP64")
    for name in ("extended_scalar", "extended_vector"):
        obj = output / f"{name}.o"
        src = Path(__file__).with_name(f"{name}.c")
        run([cc, *c_flags, "-c", src, "-o", obj], check=True)
        objects.append(obj)

    copyfile(reference / "LICENSE", directory / "LICENSE.openblas-reference")
    return objects
