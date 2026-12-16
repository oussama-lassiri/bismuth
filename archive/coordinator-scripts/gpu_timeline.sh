#!/usr/bin/env bash
set -euo pipefail
OUT="/home/oussama/.t3/scratch/bismuth-coordinator/last_nsys"
rm -f "${OUT}.nsys-rep" "${OUT}.sqlite"
nsys profile --trace=cuda --stats=true -o "$OUT" "$@" 2>&1 | awk '/cuda_gpu_kern_sum/,/^$/' | head -n 35
