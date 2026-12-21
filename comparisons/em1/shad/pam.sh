#!/bin/bash
set -euo pipefail
src=$(realpath "$(dirname "$0")")
variant=${1:-pam}
flags=()
case $variant in
    pam) ;;
    pam-os) flags=(-DPAM_OS);;
    *) exit 2;;
esac
mkdir -p "bin/$variant"
python3 "$src/persistent.py" "$variant"
nvcc -ccbin "$CXX" -O3 -std=c++17 -arch=sm_80 -Xcompiler -fPIC --shared -Ibismuth/gpu "${flags[@]}" -I"bin/$variant" -I"$src" device.cu -lcublas -o "bin/$variant"/lib269_clean.so
