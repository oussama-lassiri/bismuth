#!/bin/bash -l
# Run a roster of quda_laph LAPH_QUARK_PERAMBULATORS configurations on one A100.
# Submit from the extracted qlaph-cluster directory after build.sbatch passed, e.g.
#   GAUGE=/path/qE_1 BASIS=/path/basis24 TSRC=0,24,12 sbatch run.sbatch
# Environment (defaults in brackets):
#   GAUGE    openQCD-2.4.3 export file (= CERN format), 48x24^3 unless DIMS says otherwise
#   BASIS    our basis file (LE f64 [t][vec][xyz][c][re,im], xyz=(x*n+y)*n+z, NV_IN vectors) or
#            'compute' = let quda_laph compute LapH vectors (stout STOUT_ITER x STOUT_RHO, TRLM-3D)
#   TSRC     comma separated source times; the FIRST one is a warm-up (autotuning) and is reported
#            separately [24,0,12]
#   ROSTER   roster file [roster.txt]   ONLY  space separated roster names to run [all]
#   DIMS ["24 24 24 48"]  NEV [200]  NV_IN [200]  KAPPA [0.13270]  CSW [1.9095187]
#   KEEP     roster names whose perambulator files are kept [first roster entry]
#   TUNEDIR  QUDA tune cache, one per job, because two jobs may run at once [$W/tune]   QUDA_ENABLE_DEVICE_MEMORY_POOL [0]
#   REF_TABLE / REF_TSRC  our 800x800 table for one source time -> element-wise comparison
#SBATCH --job-name=qlaph-run
#SBATCH --account=zim_gpu
#SBATCH --partition=gpushort
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=run-%j.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ -z ${QLAPH_DRYRUN:-} && -z ${QLAPH_NOMODULE:-} ]]; then
  module purge
  module load 2025 GCC/14.3.0 OpenMPI/5.0.8 CMake/3.31.8 CUDA/12.9.1
  source ./libpath.sh
fi
set -u
top=$PWD
: "${GAUGE:?set GAUGE}" "${BASIS:?set BASIS (file or compute)}"
TSRC=${TSRC:-24,0,12} ROSTER=${ROSTER:-$top/roster.txt} ONLY=${ONLY:-}
DIMS=${DIMS:-24 24 24 48} NEV=${NEV:-200} NV_IN=${NV_IN:-200}
KAPPA=${KAPPA:-0.13270} CSW=${CSW:-1.9095187}
STOUT_ITER=${STOUT_ITER:-20} STOUT_RHO=${STOUT_RHO:-0.1}
read -r NX NY NZ NT <<< "$DIMS"
job=${SLURM_JOB_ID:-local$$}
W=$top/runs-$job; mkdir -p "$W/out" "$W/logs" "$W/xml" "$W/tune"
export LD_LIBRARY_PATH="$top/quda-install/lib:$top/openblas/lib:${LD_LIBRARY_PATH:-}"
# The first source time of each entry pays for tuning and is reported separately. Memory pool off: the pool adds ~7% peak memory, which MG b16 cannot afford on 40 GB.
TUNEDIR=${TUNEDIR:-$W/tune}; mkdir -p "$TUNEDIR"
export QUDA_RESOURCE_PATH=$TUNEDIR QUDA_ENABLE_TUNING=1
export QUDA_ENABLE_DEVICE_MEMORY_POOL=${QUDA_ENABLE_DEVICE_MEMORY_POOL:-0}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-16}} OPENBLAS_NUM_THREADS=1
EXE=${EXE:-$top/quda_laph-build/quda_laph}
MPIRUN=${MPIRUN:-mpirun -n 1 --bind-to none}
{
  date -Is; hostname
  # Diagnostics only: never allowed to end the job (the short query is the one the race jobs use).
  [[ -n ${QLAPH_DRYRUN:-} ]] || nvidia-smi --query-gpu=name,uuid,memory.total,driver_version,clocks.max.sm --format=csv \
      || nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv || echo "nvidia-smi query failed"
  [[ ! -f build.sha256 ]] || sha256sum -c build.sha256
  echo "GAUGE=$GAUGE BASIS=$BASIS TSRC=$TSRC DIMS=$DIMS NEV=$NEV KAPPA=$KAPPA CSW=$CSW OMP=$OMP_NUM_THREADS"
} | tee "$W/env.txt"

if [[ -z ${QLAPH_DRYRUN:-} ]] && ldd "$EXE" 2>&1 | grep "not found"; then echo "missing libraries"; exit 1; fi
timev=(env); if [[ -x /usr/bin/time ]]; then timev=(/usr/bin/time -v); fi
# quda_laph wants a CLS-style gauge file name <ens>r<chain>n<cfg>
ln -sf "$(realpath "$GAUGE")" "$W/EMr001n1"
gauge=$W/EMr001n1
common=(--dims "$DIMS" --gauge "$gauge" --kappa "$KAPPA" --csw "$CSW" --nev "$NEV" --tsrc "$TSRC" --gflops)
if [[ $BASIS == compute ]]; then
  # SMEAR_QUARK_FIELD: computes and writes the vectors once; every roster entry then reads them
  python3 tools/make_input.py "${common[@]}" --compute-ev --evstub "$W/ev/lev" --stout-iter "$STOUT_ITER" \
      --stout-rho "$STOUT_RHO" --sigma 1.0 --out "$W/out/evtest" --ev-only --solver bicgstab > "$W/xml/eigvecs.xml"
  mkdir -p "$W/ev"
  if [[ -z ${QLAPH_DRYRUN:-} ]]; then
    (cd "$W" && $MPIRUN "$EXE" -i "$W/xml/eigvecs.xml" -npartitions 1 1 1 1 < /dev/null) 2>&1 | python3 -u tools/stamp.py > "$W/logs/eigvecs.log"
  fi
  evopts=(--evstub "$W/ev/lev" --stout-iter "$STOUT_ITER" --stout-rho "$STOUT_RHO" --sigma 1.0)
else
  mkdir -p "$W/ev"
  # Always the C++ converter: the path rehearsed end to end (byte-identical to tools/basis_to_qlaph.py).
  g++ -O2 -std=c++17 -o "$W/basis_to_qlaph" tools/basis_to_qlaph.cc; conv=("$W/basis_to_qlaph")
  "${conv[@]}" "$BASIS" "$NX" "$NT" "$NV_IN" "$W/ev/lev" --nev "$NEV" \
      2>&1 | tee "$W/logs/convert.log"
  evopts=(--evstub "$W/ev/lev")
fi

first=""
while IFS='|' read -r name opts <&3; do
  name=${name#"${name%%[![:space:]]*}"}; name=${name%"${name##*[![:space:]]}"}; [[ -z $name || $name == \#* ]] && continue
  [[ -n $ONLY && " $ONLY " != *" $name "* ]] && continue
  first=${first:-$name}
  keep=${KEEP:-$first}
  eval "extra=($opts)"
  python3 tools/make_input.py "${common[@]}" "${evopts[@]}" --out "$W/out/$name/peramb" "${extra[@]}" > "$W/xml/$name.xml"
  mkdir -p "$W/out/$name"
  echo "=== $name  $(date -Is)  ${extra[*]}"
  if [[ -n ${QLAPH_DRYRUN:-} ]]; then echo "+ $MPIRUN $EXE -i $W/xml/$name.xml -npartitions 1 1 1 1"; continue; fi
  ( while sleep 1; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done ) > "$W/logs/$name.gpumem" 2>/dev/null &
  mon=$!
  set +e
  (cd "$W/out/$name" && "${timev[@]}" $MPIRUN "$EXE" -i "$W/xml/$name.xml" -npartitions 1 1 1 1 < /dev/null) 2>&1 \
      | stdbuf -oL python3 -u tools/stamp.py > "$W/logs/$name.log"
  rc=${PIPESTATUS[0]}
  set -e
  kill $mon 2>/dev/null || true
  echo "exit $rc  peak GPU MiB $(sort -n "$W/logs/$name.gpumem" | tail -1)" | tee -a "$W/logs/$name.log"
  python3 tools/read_peramb.py "$W/out/$name/peramb" info | head -3 | tee -a "$W/logs/$name.log" || true
  if [[ -n ${REF_TABLE:-} && -n ${REF_TSRC:-} ]]; then
    python3 tools/read_peramb.py "$W/out/$name/peramb" compare "$REF_TSRC" "$REF_TABLE" --nt "$NT" | tee -a "$W/logs/$name.log" || true
  fi
  [[ " $keep " == *" $name "* ]] || rm -rf "$W/out/$name"
done 3< "$ROSTER"
python3 tools/parse_logs.py --csv "$W"/logs/*.log | grep -v '^log,.*eigvecs' > "$W/summary.csv" || true
column -s, -t < "$W/summary.csv" | cut -c1-220 || true
grep -q . "$W/summary.csv"
echo "RUN DONE $(date -Is)  results in $W"
