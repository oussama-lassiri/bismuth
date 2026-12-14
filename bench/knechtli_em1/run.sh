#!/usr/bin/env bash
# Runner for bench_knechtli_em1 (out-of-tree benchmark of bismuth 4c86b70 at Em1 scale).
# Usage: ./run.sh smoke | stage1 | stage2 | stage3 | all
# Every measured unit runs in a fresh process; results/<unit>.log keeps the full output, results/runlog.txt the timeline.
set -euo pipefail
R=$(cd "$(dirname "$0")" && pwd -P)
BIN=$R/target/release/bench_knechtli_em1
MPI=$HOME/.local/opt/mpich
MS4=$R/openqcd/openQCD-2.4.3/main/ms4
export KB_GPU_DIR=$R/gpu
export KB_MKL=$HOME/.t3/scratch/bismuth-coordinator/persistent/physics/vendor/lib/libmkl_rt.so.2
export KB_OPENBLAS=$HOME/.local/opt/openblas-0.3.34/lib/libopenblas.so
MASK=0,2,4,6,8,10,12,14,16-31          # 24 physical cores: one thread on each of the 8 P-cores + the 16 E-cores
LOCK=$HOME/.t3/scratch/bismuth-coordinator/persistent/cpu.lock
QUIET=$HOME/.t3/scratch/bismuth-coordinator/quiet.sh
OUT=$R/results
mkdir -p "$OUT" "$R/data"
cd "$R"

cputemp() { for h in /sys/class/hwmon/*; do [[ $(cat $h/name) == coretemp ]] && { echo $(( $(cat $h/temp1_input) / 1000 )); return; }; done; echo NA; }
gpustate() { nvidia-smi --query-gpu=temperature.gpu,memory.used,power.draw,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' ; }
throttle() { cat /sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count 2>/dev/null || echo NA; }
cool() { # wait (max 180 s) until CPU package <= COOL_C (55) C and GPU <= 50 C so every unit starts from a comparable state
  local t0=$SECONDS
  while (( SECONDS - t0 < 180 )); do
    local c g; c=$(cputemp); g=$(gpustate | cut -d, -f1)
    [[ $c != NA && $c -le ${COOL_C:-55} && ${g:-0} -le 50 ]] && return 0
    sleep 3
  done
  echo "cool: still warm after 180 s (cpu=$(cputemp) gpu=$(gpustate))" | tee -a "$OUT/runlog.txt"
}
busy_jiffies() { awk '/^cpu /{print $2+$3+$4+$7+$8+$9}' /proc/stat; } # user nice system irq softirq steal, all CPUs
FOREIGN_MAX=${FOREIGN_MAX:-1.0}   # max average CPU cores used by OTHER tenants during a unit before it is retried
unit() { # unit <name> <command...>: one fresh process, quiet + cool before, outside-load accounting, up to 3 attempts
  local name=$1; shift
  local attempt rc
  for attempt in 1 2 3; do
    "$QUIET" 2 1800 >> "$OUT/runlog.txt" || echo "quiet.sh: host never quiet within 30 min before $name" | tee -a "$OUT/runlog.txt"
    cool
    echo "== $(date -Is) START $name attempt=$attempt load=$(cut -d' ' -f1-3 /proc/loadavg) cpuC=$(cputemp) gpu[T,MiB,W,%]=$(gpustate) pkg_throttle=$(throttle)" | tee -a "$OUT/runlog.txt"
    rc=0
    local b0 t0 b1 t1
    b0=$(busy_jiffies); t0=$(date +%s.%N)
    /usr/bin/time -f "%e %U %S" -o "$OUT/$name.rusage" "$@" > "$OUT/$name.log" 2>&1 || rc=$?
    b1=$(busy_jiffies); t1=$(date +%s.%N)
    local acct
    acct=$(python3 -I -c "
b0,b1,t0,t1=$b0,$b1,$t0,$t1
e,u,s=map(float,open('$OUT/$name.rusage').read().split()[-3:])
wall=t1-t0; total=(b1-b0)/100.0; own=u+s; foreign=max(0.0,total-own)/wall
print(f'wall_s={wall:.1f} own_cpu_s={own:.1f} host_busy_cpu_s={total:.1f} foreign_cores={foreign:.2f}')")
    echo "RESULT what=host_load unit=$name attempt=$attempt $acct" >> "$OUT/$name.log"
    echo "== $(date -Is) END   $name rc=$rc $acct load=$(cut -d' ' -f1-3 /proc/loadavg) cpuC=$(cputemp) gpu[T,MiB,W,%]=$(gpustate) pkg_throttle=$(throttle)" | tee -a "$OUT/runlog.txt"
    grep -E "^RESULT|panicked|rror" "$OUT/$name.log" | cut -c1-400 || true
    if (( rc != 0 )); then echo "== FAILED: $name rc=$rc (see $OUT/$name.log)" | tee -a "$OUT/runlog.txt"; return $rc; fi
    local fc=${acct##*foreign_cores=}
    if python3 -I -c "import sys; sys.exit(0 if $fc <= $FOREIGN_MAX else 1)"; then return $rc; fi
    echo "== contaminated: $name attempt $attempt saw $fc cores of outside load; retrying" | tee -a "$OUT/runlog.txt"
    mkdir -p "$OUT/contaminated"; mv "$OUT/$name.log" "$OUT/contaminated/$name.attempt$attempt.log"
  done
  echo "== $name: all 3 attempts contaminated; keeping the last one, marked" | tee -a "$OUT/runlog.txt"
  cp "$OUT/contaminated/$name.attempt3.log" "$OUT/$name.log"; echo "RESULT what=host_load unit=$name contaminated=1" >> "$OUT/$name.log"
  return $rc
}
idle() {
  echo "== $(date -Is) idle check: $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$OUT/runlog.txt"
  "$QUIET" 2 900 >> "$OUT/runlog.txt" || echo "idle: host still busy after 15 min (each unit waits again before it starts)" | tee -a "$OUT/runlog.txt"
}
CPU=(taskset -c "$MASK" nice -n 10 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1)   # plain command prefix (works under /usr/bin/time)

gpu_stage() { # bc quark ts nev
  unit "s1_gpu_$1_$2_nev$4" "${CPU[@]}" "$BIN" gpu --bc "$1" --quark "$2" --ts "$3" --nev "$4" --cnfg "$R/cnfg" --data "$R/data"
}
cpu_stage() { # bc quark nev
  unit "s2_bismuth_cpu_$1_$2_nev$3" "${CPU[@]}" "$BIN" cpu --bc "$1" --quark "$2" --nev "$3" --tsrc 16 --nrhs 16 --cnfg "$R/cnfg" --data "$R/data"
}
ms4_stage() { # tag bctype kappa solver
  local tag=$1 bct=$2 kappa=$3 solver=$4 name=Em1Per_ bcl="type         3"
  if [[ $bct == 0 ]]; then name=Em1Opn_; bcl=$'type         0\ncG           1.0\ncF           1.0'; fi
  local d=$OUT/ms4/$tag p=$R/data/ms4prop/$tag
  rm -rf "$d" "$p"; mkdir -p "$d/log" "$p"
  local sol
  if [[ $solver == SAP_GCR ]]; then
    sol=$'[Solver 0]\nsolver       SAP_GCR\nnkv          16\nisolv        1\nnmr          4\nncy          5\nnmx          256\nistop        0\nres          1.0e-10\n\n[SAP]\nbs           4 4 4 4'
  else
    sol=$'[Solver 0]\nsolver       DFL_SAP_GCR\nnkv          16\nisolv        1\nnmr          4\nncy          5\nnmx          128\nistop        0\nres          1.0e-10\n\n[SAP]\nbs           4 4 4 4\n\n[Deflation subspace]\nbs           4 4 4 4\nNs           28\n\n[Deflation projection]\nnkv          16\nnmx          64\nres          1.0e-2\nnmx_gcr      24\nres_gcr      1.0e-2\n\n[Deflation subspace generation]\nkappa        '"$kappa"$'\nmu           0.005\nninv         10\nnmr          4\nncy          4'
  fi
  cat > "$d/ms4.in" <<EOF
[Run name]
name         $name

[Log directory]
log_dir      $d/log

[Configurations]
type         e
cnfg_dir     $R/cnfg
block_dir    $R/cnfg
local_dir    $R/cnfg
nio_nodes    1
nio_streams  1
first        1
last         1
step         1

[Propagators]
types        e
cnfg_dir     $p
block_dir    $p
local_dir    $p
bs           8 12 12 24
nio_nodes    1
nio_streams  1

[Random number generator]
level        0
seed         73099

[Dirac operator]
kappa        $kappa
mu           0.0
isw          0
csw          1.769

[Boundary conditions]
$bcl
theta        0.0 0.0 0.0

[Source fields]
x0           16
nsrc         16

$sol
EOF
  unit "s2_openqcd_$tag" bash -c "cd '$d' && taskset -c '$MASK' nice -n 10 env OMP_NUM_THREADS=1 /usr/bin/time -v '$MPI/bin/mpiexec' -np 24 '$MS4' -i ms4.in; rc=\$?; cat '$d'/log/*.ms4.log; exit \$rc"
  rm -rf "$p"
}
tables() { # engine kind n nev round [extra...]
  local e=$1 k=$2 n=$3 nev=$4 r=$5; shift 5
  local obt=1; [[ $e == ob-inner ]] && obt=24
  unit "s3_${k}_n${n}_${e}_r${r}" taskset -c "$MASK" nice -n 10 env OPENBLAS_NUM_THREADS=$obt OMP_NUM_THREADS=1 MKL_THREADING_LAYER=GNU MKL_INTERFACE_LAYER=LP64 \
    "$BIN" tables --engine "$e" --kind "$k" --n "$n" --nev "$nev" --round "$r" --cnfg "$R/cnfg" --data "$R/data" "$@"
}
stage3_rounds() { # nev n800 reps
  local nev=$1 n=$2 reps=$3
  local engines=(bismuth mkl-outer mkl-inner ob-outer ob-inner gpu)
  tables mkl-inner single "$n" "$nev" 0 --reps 1 --write-ref 1
  tables mkl-inner batch6 "$n" "$nev" 0 --reps 1 --write-ref 1
  [[ ${GEN1300:-1} == 1 ]] && tables mkl-inner single 1300 "$nev" 0 --reps 1 --write-ref 1
  for r in 1 2 3; do
    local order=("${engines[@]:r-1}" "${engines[@]:0:r-1}")
    for e in "${order[@]}"; do tables "$e" single "$n" "$nev" "$r" --reps "$reps"; done
    for e in "${order[@]}" dynamic; do tables "$e" batch6 "$n" "$nev" "$r" --reps "$reps"; done
    if [[ ${GEN1300:-1} == 1 ]]; then for e in "${order[@]}"; do tables "$e" single 1300 "$nev" "$r" --reps "$reps"; done; fi
  done
}

with_lock() { exec 8>"$LOCK"; flock -w 3600 8 || { echo "cpu.lock busy for 1 h"; exit 1; }; }

phase=${1:-}
case $phase in
  smoke)
    with_lock; idle
    gpu_stage per charm 16,24 16
    cpu_stage per charm 16
    unit s3_prep_nev16 "${CPU[@]}" "$BIN" prep --nev 16 --gen1300 0 --cnfg "$R/cnfg" --data "$R/data"
    GEN1300=0 stage3_rounds 16 64 2
    ;;
  stage1)
    with_lock; idle
    gpu_stage per charm 16,24 200
    gpu_stage per light 16,24 200
    gpu_stage opn charm 16 200
    gpu_stage opn light 16 200
    ;;
  stage2)
    with_lock; idle
    cpu_stage per charm 200
    cpu_stage per light 200
    cpu_stage opn charm 200
    cpu_stage opn light 200
    ms4_stage per_charm_sap 3 0.12048192771084337 SAP_GCR
    ms4_stage per_light_sap 3 0.13623978201634878 SAP_GCR
    ms4_stage opn_charm_sap 0 0.12048192771084337 SAP_GCR
    ms4_stage opn_light_sap 0 0.13623978201634878 SAP_GCR
    ms4_stage per_light_dfl 3 0.13623978201634878 DFL_SAP_GCR
    ;;
  stage3)
    with_lock; idle
    [[ -f "$R/data/s3_nev200/F_single.bin" ]] || unit s3_prep_nev200 "${CPU[@]}" "$BIN" prep --nev 200 --cnfg "$R/cnfg" --data "$R/data"
    stage3_rounds 200 800 5
    ;;
  all) "$0" stage1 && "$0" stage2 && "$0" stage3 ;;
  *) echo "usage: $0 smoke|stage1|stage2|stage3|all"; exit 2 ;;
esac
