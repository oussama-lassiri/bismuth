#!/usr/bin/env bash
# Builds target/release/libdirac_gpu.so and libmeson_gpu.so (the paths bench_dirac and the documents use) and the
# tests tests/gpu_smoke.c and tests/gpu_duet.c. It only compiles; --run then runs those tests, on the GPU.
# NVCC, ARCH (default sm_89, with PTX for newer cards) and OUT can be set.
set -euo pipefail
cd "$(dirname "$0")/.."
out="${OUT:-target/release}"
mkdir -p "$out"
if [[ -n "${EBROOTCUDA:-}" ]]; then export LIBRARY_PATH="$EBROOTCUDA/lib64:${LIBRARY_PATH:-}"; fi
# -cudart shared: one CUDA runtime in the process, so the caller and both libraries agree on the current device.
nvcc=("${NVCC:-nvcc}" -O3 -std=c++17 -arch="${ARCH:-sm_89}" -cudart shared)
for name in dirac_gpu meson_gpu; do
    log="$out/$name.ptxas.log"
    "${nvcc[@]}" --shared -Xcompiler -fPIC -Xptxas=-v "gpu/$name.cu" -lcublas -o "$out/lib$name.so" 2>"$log" || { tail -30 "$log"; exit 1; }
    if grep -E '[1-9][0-9]* bytes spill (stores|loads)' "$log"; then echo "register spills in $name"; exit 1; fi
done
for test in gpu_smoke gpu_duet; do
    "${nvcc[@]}" -Xcompiler -Wall,-Wextra,-Werror,-pthread -Igpu "tests/$test.c" -L"$out" -ldirac_gpu -lmeson_gpu -lcublas -lpthread -o "$out/$test"
done
if [[ ${1:-} == --run ]]; then
    for test in gpu_smoke gpu_duet; do LD_LIBRARY_PATH="$out:${LD_LIBRARY_PATH:-}" "$out/$test"; done
fi
