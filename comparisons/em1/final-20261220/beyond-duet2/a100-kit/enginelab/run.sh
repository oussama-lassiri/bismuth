#!/bin/bash
# run.sh RACE N OUT : build and run both stages. A failed part is reported and the rest still runs.
# comet/ holds the Comet solver and Spectrum projection of the parallel thread, source unchanged.
set -uo pipefail
ulimit -c 0
cd "$(dirname "$0")"
RACE=$1 N=$2 OUT=$3
mkdir -p bin/duet3 bin/profile3 bin/comet bin/profilec bin/cometspec "$OUT"
nvcc --version | tail -1
nv=(nvcc -ccbin "${CXX:-g++}" -O3 -std=c++17 -arch=sm_80 -Iinc/bismuth/gpu -Iinc)
lab=("${nv[@]}" -Xcompiler -fopenmp -Iinc/bin/duet -Iinc/duet-src)
echo "=== Stage 1: one solver step, timed alone on a synthetic field ==="
"${lab[@]}" -Iinc/engine -Ihoplab -Iduet3 hoplab/hoplab.cu -lcublas -lgomp -o bin/hoplab > "$OUT/build-hoplab.log" 2>&1 || echo "STAGE1 hoplab BUILD FAILED: $(grep -m1 error "$OUT/build-hoplab.log")"
"${lab[@]}" -DCOMET -Icomet hoplab/hoplab.cu -lcublas -lgomp -o bin/cometlab > "$OUT/build-cometlab.log" 2>&1 || echo "STAGE1 cometlab BUILD FAILED: $(grep -m1 error "$OUT/build-cometlab.log")"
for z in 2 3; do
    test -x bin/hoplab && { timeout 300 bin/hoplab $((2 * N)) "$N" 24 "$z" 2>&1 | sed "s/^/STAGE1 duet z$z /" | tee -a "$OUT/stage1.txt" || echo "STAGE1 hoplab z$z FAILED"; }
    test -x bin/cometlab && { timeout 300 bin/cometlab $((2 * N)) "$N" 24 "$z" 2>&1 | sed "s/^/STAGE1 comet z$z /" | tee -a "$OUT/stage1.txt" || echo "STAGE1 cometlab z$z FAILED"; }
done
echo "=== Stage 2: complete solver on the race kit's tuning inputs ==="
if ! test -x "$RACE/bin/bench_openblas_slice" || ! test -f "$RACE/bin/duet2/lib269_clean.so"; then
    echo "STAGE2 SKIPPED: no built race folder at $RACE"
    exit 0
fi
for f in device.cu fold.cuh layout.cuh trace.cuh projection.cu bin/clean.inc bin/profile.inc bismuth/gpu/dirac_mg.cuh engine/duet2.cuh; do
    cmp -s "inc/$f" "$RACE/$f" || echo "STAGE2 NOTE: $f differs from the race folder"
done
eng=("${nv[@]}" -Xcompiler -fPIC --shared -Iinc/bin -Iduet3 duet3/device3.cu -lcublas)
"${eng[@]}" -o bin/duet3/lib269_clean.so > "$OUT/build-duet3.log" 2>&1 || echo "STAGE2 duet3 BUILD FAILED: $(grep -m1 error "$OUT/build-duet3.log")"
"${eng[@]}" -DDUET_PROFILE -o bin/profile3/lib269_clean.so > "$OUT/build-profile3.log" 2>&1 || echo "STAGE2 profile3 BUILD FAILED: $(grep -m1 error "$OUT/build-profile3.log")"
com=("${nv[@]}" -Xcompiler -fPIC --shared -Iinc/bin comet/device2.cu -lcublas)
"${com[@]}" -o bin/comet/lib269_clean.so > "$OUT/build-comet.log" 2>&1 || echo "STAGE2 comet BUILD FAILED: $(grep -m1 error "$OUT/build-comet.log")"
"${com[@]}" -DDUET_PROFILE -o bin/profilec/lib269_clean.so > "$OUT/build-profilec.log" 2>&1 || echo "STAGE2 profile-comet BUILD FAILED: $(grep -m1 error "$OUT/build-profilec.log")"
# Comet with the Spectrum projection: both libraries in one folder, which the launcher puts first on the path.
if test -f bin/comet/lib269_clean.so && "${nv[@]}" -Xcompiler -fPIC --shared comet/spectrum_marked.cu -lcublas -o bin/cometspec/libprojection.so > "$OUT/build-spectrum.log" 2>&1; then
    cp bin/comet/lib269_clean.so bin/cometspec/
else
    echo "STAGE2 spectrum BUILD FAILED: $(grep -m1 error "$OUT/build-spectrum.log")"
fi
python3 -B stage2.py "$RACE" "$N" "$OUT" || echo "STAGE2 FAILED: stage2.py exit $?"
