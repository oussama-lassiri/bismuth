#!/bin/bash
# build.sh : Duet3 engine (scored and profile builds) and the unchanged Duet2 control, into ../bin/{duet3,profile3,control,profile2}
set -euo pipefail
cd "$(dirname "$0")"
G=/home/oussama/.t3/scratch/bismuth-coordinator/persistent/gpu277
F=$G/race/work/full/gpu278
E=$G/race/gpu278/engine
( cd "$G" && source dev/env.sh && cd - >/dev/null
  nv=(nvcc -ccbin "$CXX" -O3 -std=c++17 -arch=sm_80 -Xcompiler -fPIC --shared -I"$F/bin" -I"$F/bismuth/gpu" -I"$F")
  mkdir -p ../bin/duet3 ../bin/profile3 ../bin/control ../bin/profile2
  "${nv[@]}" -I. -DDUET_PILOT device3.cu -lcublas -o ../bin/duet3/lib269_clean.so
  "${nv[@]}" -I. -DDUET_PILOT -DDUET_PROFILE device3.cu -lcublas -o ../bin/profile3/lib269_clean.so
  "${nv[@]}" -I"$E" -DDUET_PILOT "$E/device2.cu" -lcublas -o ../bin/control/lib269_clean.so
  "${nv[@]}" -I"$E" -DDUET_PILOT -DDUET_PROFILE "$E/device2.cu" -lcublas -o ../bin/profile2/lib269_clean.so )
