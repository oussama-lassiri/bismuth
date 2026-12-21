#!/usr/bin/env bash
# Run OpenBLAS 0.3.34 BLAT and CBLAS conformance against Bismuth LP64.
set -euo pipefail

die() { printf '%s\n' "$*" >&2; exit 2; }
(( $# >= 1 && $# <= 2 )) || die "Usage: FC=gfortran CC=cc $0 OPENBLAS_SOURCE [LIBBISMUTH_SO]"
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
source_tree=$(realpath -e -- "$1")
lib=$(realpath -e -- "${2:-$repo/target/full-lapack/lp64/libbismuth.so}")
[[ -f $lib && -r $lib ]] || die "Not a readable library: $lib"
grep -Eq '^VERSION[[:blank:]]*=[[:blank:]]*0\.3\.34[[:blank:]]*$' "$source_tree/Makefile.rule" ||
    die "Expected an OpenBLAS 0.3.34 source tree"
fc=$(type -P -- "${FC:-gfortran}") || die "FC must name an executable (use a wrapper for flags)"
cc=$(type -P -- "${CC:-cc}") || die "CC must name an executable (use a wrapper for flags)"
fc=$(realpath -s -- "$fc")
cc=$(realpath -s -- "$cc")
[[ -x $fc && -f $fc && -x $cc && -f $cc ]] || die "FC and CC must be executable files"

work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd -- "$work"
export LC_ALL=C OPENBLAS_NUM_THREADS=1 OPENBLAS_DEFAULT_NUM_THREADS=1 GOTO_NUM_THREADS=1 OMP_NUM_THREADS=1
unset LD_PRELOAD LD_AUDIT
export LD_LIBRARY_PATH="$work" TMPDIR="$work"
ulimit -c 0
ln -s -- "$lib" libbismuth.so
cp -- "$source_tree/test/xerbla_test.c" "$source_tree/cblas.h" \
    "$source_tree"/ctest/{c_?[23]chke.c,c_?blas[23].c,c_?blat[23]c.c,auxiliary.c,c_xerbla.c,constant.c,cblas_test.h} .
# Fix the upstream GER prefix collision only in the copied error-exit tests.
sed -i -E '/strncmp\( sf,"cblas_[cz]ger[uc]",10\)/s/,10\)/,11)/' c_{c,z}2chke.c
# Supply only the test ABI in place of common.h and its generated config.h.
cat > common.h <<'HEADER'
#ifndef BLAT_TEST_ABI_H
#define BLAT_TEST_ABI_H
#include <stddef.h>
#include <stdint.h>
typedef int32_t blasint;
typedef uint16_t bfloat16, hfloat16;
typedef float _Complex openblas_complex_float;
typedef double _Complex openblas_complex_double;
typedef void (*openblas_xerbla_handler)(const char *, const blasint *, size_t);
#define OPENBLAS_XERBLA_HANDLER_DEFINED
#define BLASFUNC(name) name##_
openblas_xerbla_handler openblas_set_xerbla(openblas_xerbla_handler);
void xerbla_(char *, blasint *, blasint);
#endif
HEADER
"$cc" -DOPENBLAS_TEST_USE_XERBLA_HANDLER -c xerbla_test.c
fflags=(-O1 -std=legacy -fno-tree-vectorize)
result=0
run_test() {
    local exe=$1 input=$2 cases=$3 layouts=$4 status=0 summary=${1:1}
    "./$exe" <"$input" >"$exe.log" 2>&1 || status=$?
    if [[ $layouts == 1 && -f ${summary^^}.SUMM ]]; then cat "${summary^^}.SUMM" >>"$exe.log"; fi
    if ! awk -v name="$exe" -v status="$status" -v cases="$cases" -v layouts="$layouts" '
        FILENAME == ARGV[1] { if ($2 == "T" && /PUT F FOR NO TEST/) expected[tolower($1)]=1; next }
        /^[[:space:]]*Test of subprogram number/ { seen++; if ($5 != seen) bad=1 }
        /^[[:space:]]*----- PASS -----[[:space:]]*$/ { passed++; next }
        /PASSED THE TESTS OF ERROR-EXITS/ { error_passes[tolower($1)]++; exits++; next }
        /PASSED THE .*COMPUTATIONAL TESTS \( *[0-9]+ CALLS?\)/ {
            routine=tolower($1); count=$(NF-1); sub(/^\(/, "", count)
            if (!(routine in expected) || count+0 == 0) bad=1
            if ($4 ~ /^(COLUMN|ROW)-MAJOR$/ && ++layout_passes[routine,$4] != 1) bad=1
            numerical[routine]++; calls += count; passed++
        }
        /^[[:space:]]*END OF TESTS[[:space:]]*$/ { ended++ }
        /COLUMN-MAJOR AND ROW-MAJOR DATA LAYOUTS ARE TESTED/ { both=1 }
        /(^|[^A-Z])(FAIL|FAILED|FAILURE|SUSPECT|FATAL|ABANDONED|UNRECOGNIZED)([^A-Z]|$)|NOT (BE )?TESTED|runtime error|SIG(SEGV|ABRT|FPE)/ { bad=1 }
        END {
            for (routine in expected) {
                routines++
                if (error_passes[routine] != 1 || numerical[routine] != layouts) bad=1
            }
            printf "%s: %d numerical passes, %d calls in passing summaries, %d error-exit passes (exit %d)\n",
                   name, passed, calls, exits, status
            if (status || bad) exit 1
            if (cases) { if (seen != cases || passed != cases) exit 1 }
            else if (!routines || ended != 1 || exits != routines || passed != routines*layouts || (layouts == 2 && !both)) exit 1
        }
    ' "$input" "$exe.log"; then
        printf 'FAIL: %s\n' "$exe" >&2
        cat -- "$exe.log" >&2
        result=1
    fi
}
prepare_input() {
    awk '/TO TEST ERROR EXITS/ && /^[TF][[:blank:]]/ { sub(/^F/, "T"); switches++ }
         { print }
         END { if (switches != 1) exit 1 }' "$1" > "$2" ||
        die "Unexpected error-exit switch in $1"
}
for p in s d c z; do
    cases=13
    [[ $p == s || $p == d ]] || cases=10
    exe=x${p}blat1
    if "$fc" "${fflags[@]}" -o "$exe" "$source_tree/test/${p}blat1.f" ./libbismuth.so; then
        run_test "$exe" /dev/null "$cases" 0
    else
        result=1
    fi
    for level in 2 3; do
        exe=x${p}blat$level
        prepare_input "$source_tree/test/${p}blat$level.dat" "$exe.in"
        if "$fc" "${fflags[@]}" -o "$exe" "$source_tree/test/${p}blat$level.f" xerbla_test.o ./libbismuth.so; then
            run_test "$exe" "$exe.in" 0 1
        else
            result=1
        fi

        exe=x${p}cblat$level
        prepare_input "$source_tree/ctest/${p}in$level" "$exe.in"
        if "$cc" -O1 -DADD_ -DCBLAS -DOPENBLAS_CONST= -o "$exe" "c_${p}blat${level}c.c" "c_${p}blas$level.c" \
            "c_$p${level}chke.c" auxiliary.c c_xerbla.c constant.c ./libbismuth.so -lm; then
            run_test "$exe" "$exe.in" 0 2
        else
            result=1
        fi
    done
done
exit "$result"
