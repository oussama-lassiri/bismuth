# Standalone LAPACK compatibility build

The normal Cargo build is the native Rust/CBLAS library. This optional Linux
x86-64 build adds missing LAPACK and LAPACKE routines to the same shared object.
It builds from a local OpenBLAS source tree, does not download anything, and
does not link against an OpenBLAS, LAPACK, LAPACKE, or GNU Fortran shared library.
Where Bismuth and the fallback supply the same symbol, Bismuth wins.
The exception is real GEEV, including its LAPACKE wrappers: this build uses
Netlib's solver for highly ill-conditioned real eigenproblems.

## Build

Use Python 3, Rust 1.100.1 or later with C variadics, GCC-compatible C tools,
GNU Make, and GNU binutils. The recommended source is OpenBLAS 0.3.34.dev at
commit `8c8cdaa8fdd3b94da06693fc6ef98089a4eceb9b`. The [source archive][archive]
for that commit has SHA-256 `b349deabcd5db7747ee0a49b4d4c6031b6764ce807cc227c738de7cb14a77868`.
Unpack the archive once. Pass the top-level source directory, not an installed
library or the `lapack-netlib` subdirectory:

```sh
python3 -B scripts/full_lapack/build.py /path/to/OpenBLAS-source --abi lp64
python3 -B scripts/full_lapack/build.py /path/to/OpenBLAS-source --abi ilp64
```

The OpenBLAS 0.3.34 release is also supported. It predates the GECXX routines and
requires GNU Fortran to compile the original LAQZ and workspace-rounding
routines because their release C translations are empty. The development
snapshot has C translations for those routines. Set `CC`, `FC`, or `RUSTC` to
select a compiler executable, and use `--jobs` to set the C compilation
parallelism (default 3). The regular BLAS entry points still use Bismuth Rust.
Pass `--extended` if you also need OpenBLAS' supplemental Q/X and extended
scalar/complex BLAS entry points; this option uses GNU Fortran at build time.
`qcabs1_` returns a true x87 `long double`, unlike the apparent float return
in the audited reference binary. `qlamch_` reports the host format's limits.

The library, matching LAPACKE headers, and third-party notices appear under
`target/full-lapack/<abi>/`. Preserve the `LICENSE.*` files when redistributing.
Use `-DLAPACK_ILP64` with the bundled LAPACK/LAPACKE headers or
`-DBISMUTH_ILP64` with Bismuth's headers for ILP64. GNU Fortran callers use
`-fdefault-integer-8` for ILP64. Both widths have the same canonical symbol
names; do not mix callers or link both in the same process.

## Verify

After building both widths from the pinned development source with
`--extended`, check the public exports and run the LAPACK and LAPACKE numerical
tests against the local artifacts:

```sh
python3 -B scripts/check_full_lapack.py /path/to/independent/openblas.so --extended --gecxx
```

The independent reference may be the NumPy wheel's OpenBLAS library; the
checker normalizes its symbol names. Omit `--gecxx` for the release source
and `--extended` if you did not build the supplemental routines.

Exercise the extended-precision ABI numerically with native C callers:

```sh
out="$PWD/target/full-lapack"
cc -std=c11 -Wall -Wextra -Werror tests/abi_extended.c -ldl -lm -o "$out/lp64/abi_extended"
"$out/lp64/abi_extended" "$out/lp64/libbismuth.so"
cc -std=c11 -Wall -Wextra -Werror -DBISMUTH_ILP64 tests/abi_extended.c -ldl -lm -o "$out/ilp64/abi_extended"
"$out/ilp64/abi_extended" "$out/ilp64/libbismuth.so"
```

The Fortran BLAT, CBLAS and LAPACK LIN test drivers use the **release** OpenBLAS
0.3.34 source, even when testing a Bismuth library built from the development
snapshot. The BLAT checker enables the error-exit tests; the LIN checker runs
the numerical routines and drivers:

```sh
FC=gfortran bash scripts/check_blat.sh /path/to/OpenBLAS-0.3.34
FC=gfortran bash scripts/check_netlib_lin.sh /path/to/OpenBLAS-0.3.34
```

Both use `target/full-lapack/lp64/libbismuth.so` by default; pass a second path
to test a different LP64 library.

## NumPy wheel ILP64 aliases

To supply NumPy's wheel-specific names as well as the canonical names, use
the recommended development source and the actual wheel's OpenBLAS library:

```sh
python3 -B scripts/full_lapack/build.py /path/to/OpenBLAS-source \
  --abi ilp64 --extended --numpy-abi /path/to/numpy.libs/libscipy_openblas64_.so
```

This writes `target/full-lapack/numpy-ilp64/libbismuth.so` without replacing
the canonical ILP64 build. It reads only the reference symbol table. Missing
or ambiguous public `scipy_*64_` exports are errors; aliases never fall back
to the vendor library. The wheel may still load its own library to satisfy
its dynamic loader metadata; preloading this artifact makes the matching
symbols resolve to Bismuth.

[archive]: https://codeload.github.com/OpenMathLib/OpenBLAS/tar.gz/8c8cdaa8fdd3b94da06693fc6ef98089a4eceb9b
