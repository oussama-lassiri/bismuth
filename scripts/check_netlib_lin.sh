#!/usr/bin/env bash
# Run the OpenBLAS 0.3.34 LAPACK LIN harness against Bismuth LP64.
set -euo pipefail

die() { printf '%s\n' "$*" >&2; exit 2; }
(( $# >= 1 && $# <= 2 )) || die "Usage: FC=gfortran $0 OPENBLAS_SOURCE [LIBBISMUTH_SO]"
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
source_tree=$(realpath -e -- "$1")
lib=$(realpath -e -- "${2:-$repo/target/full-lapack/lp64/libbismuth.so}")
[[ -f $lib && -r $lib ]] || die "Not a readable library: $lib"
grep -Eq '^VERSION[[:blank:]]*=[[:blank:]]*0\.3\.34[[:blank:]]*$' "$source_tree/Makefile.rule" ||
    die "Expected an OpenBLAS 0.3.34 source tree"
testing=$source_tree/lapack-netlib/TESTING
[[ -f $testing/LIN/Makefile ]] || die "Missing LAPACK LIN Makefile"
fc=$(type -P -- "${FC:-gfortran}") || die "FC must name an executable (use a wrapper for flags)"
fc=$(realpath -s -- "$fc")
[[ -x $fc && -f $fc ]] || die "Not an executable compiler: $fc"

work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir -p "$work/TESTING/LIN"
cp -- "$testing/LIN/Makefile" "$testing"/LIN/*.[fF] "$work/TESTING/LIN/"
ln -s -- "$lib" "$work/TESTING/libbismuth.so"
# Keep paths supplied by the caller out of Make's recipe expansion.
cat > "$work/fc" <<'DRIVER'
#!/bin/sh
exec "$BISMUTH_TEST_FC" "$@"
DRIVER
chmod +x "$work/fc"
cat > "$work/make.inc" <<'MAKE'
FC = ../../fc
LOADER = $(FC)
FFLAGS = -O1 -std=legacy
FFLAGS_DRV = $(FFLAGS)
LAPACKLIB = libbismuth.so
MAKE

cd -- "$work/TESTING/LIN"
export LC_ALL=C OPENBLAS_NUM_THREADS=1 OPENBLAS_DEFAULT_NUM_THREADS=1 GOTO_NUM_THREADS=1 OMP_NUM_THREADS=1
unset LD_PRELOAD LD_AUDIT
export LD_LIBRARY_PATH="$work/TESTING"
ulimit -c 0
result=0
if ! env -i PATH="$PATH" LC_ALL=C TMPDIR="$work" BISMUTH_TEST_FC="$fc" \
    make -j2 -k xlintstd xlintstz xlintsts xlintstc >build.log 2>&1; then
    cat build.log >&2
    result=1
fi

for p in d z s c; do
    [[ -x xlintst$p ]] || continue
    # Change only the error-exit switch; verify both numerical switches remain on.
    if ! awk '
        /Put T to test the (LAPACK|driver) routines/ && $1 == "T" { numerical++ }
        /Put T to test the error exits/ && /^[TF][[:blank:]]/ { sub(/^T/, "F"); changed++ }
        { print }
        END { if (numerical != 2 || changed != 1) exit 1 }
    ' "$testing/${p}test.in" >"$p.in"; then
        printf '%s: unexpected LIN input flags\n' "$p" >&2
        result=1
        continue
    fi
    status=0
    "./xlintst$p" <"$p.in" >"$p.log" 2>&1 || status=$?
    if ! awk -v name="xlintst$p" -v status="$status" '
        /passed the threshold \( *[0-9]+ tests run\)/ {
            passed += $(NF-2); summaries++; next
        }
        /out of +[0-9]+ tests failed to pass the threshold/ {
            failed += $(NF-9); total += $(NF-6); summaries++; bad=1
        }
        /failed test with value .*exceeding/ { failed++; bad=1 }
        /[0-9]+ error messages recorded/ { errors += $1; bad=1 }
        /^[[:space:]]*End of tests[[:space:]]*$/ { ended++ }
        {
            line = tolower($0)
            if (line ~ /unrecognized path|not tested|not attempted|input error|error code from|invalid integer|end of file reached|illegal value|on entry to|xerbla|fortran runtime error|sig(segv|abrt|fpe)|failed to pass the threshold/) bad=1
        }
        END {
            printf "%s: %d counted tests, %d failed thresholds, %d recorded errors, %d summaries (exit %d)\n",
                   name, passed+total, failed, errors, summaries, status
            if (status || bad || ended != 1 || passed+total == 0) exit 1
        }
    ' "$p.log"; then
        printf 'FAIL: xlintst%s\n' "$p" >&2
        cat -- "$p.log" >&2
        result=1
    fi
done
exit "$result"
