#!/bin/bash
# bin/duet2 (release), bin/pilot2 (tuning knobs from the environment), bin/profile2 (unscored breakdown)
set -euo pipefail
cd "$(dirname "$0")/../kit"
source ../../dev/env.sh
for v in duet2 pilot2 profile2; do
  mkdir -p bin/$v; flags=(); [[ $v == pilot2 ]] && flags=(-DDUET_PILOT); [[ $v == profile2 ]] && flags=(-DDUET_PROFILE)
  nvcc -ccbin "$CXX" -O3 -std=c++17 -arch=sm_80 -Xcompiler -fPIC --shared -Ibin -Ibismuth/gpu -I../engine -I. "${flags[@]}" ../engine/device2.cu -lcublas -o bin/$v/lib269_clean.so
done
