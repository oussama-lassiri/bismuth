#!/bin/bash
#SBATCH --job-name=em1hmc
#SBATCH --account=zim
#SBATCH --partition=short
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --output=em1hmc-%j.out
#
# Em1-like N_f=2 HMC (openQCD-2.4.3 qcd1): 48x24^3, beta=5.3, kappa=0.13270, csw=1.9095187,
# periodic gauge field / antiperiodic quarks in time (bc type 3), tau=2, OMF4 2-level
# integrator (fermion dt=0.1, gauge dt=0.05), SAP_GCR residuals 1e-12 (action) / 1e-11 (force).
#
# Submit from the directory holding this file, Em1like.in.template and openqcd64/ (bash build.sh):
#
#  continue stream 1 from the latest local config (no thermalization step):
#   sbatch --export=ALL,START=/path/Em1like_1,STREAM=s1c1,SEED=91001,NTR=120 run.sbatch
#  new independent stream from a quenched start (qE_2): 2 trajectories at kappa=0.1300, then
#  kappa=0.1327 (the first ~30-60 production trajectories are thermalization; see FIELD.md):
#   sbatch --export=ALL,START=/path/qE_2,STREAM=s2,SEED=92001,NTR=120,RAMP=1 run.sbatch
#
# START  exported openQCD config to start from (any file name)
# STREAM run name; creates runs/<STREAM> (must not exist yet)
# SEED   ranlux seed; use a NEW seed for every job
# NTR    production trajectories (2 MDU each; multiple of DCNFG). qcd1 has no wall-clock stop:
#        size NTR to the 12 h limit (measure sec/traj from the first job's log; configs are saved
#        every DCNFG trajectories, so a job killed at the time limit still leaves usable configs)
# DCNFG  save every DCNFG trajectories (default 2)
# RAMP   1 = do the kappa=0.1300 two-trajectory step first (needed from a quenched config)
# LAUNCH MPI launcher prefix (default "srun --cpu-bind=cores -n 64")
# QCD1   path to the qcd1 binary (default openqcd64/main/qcd1)
# DRYRUN 1 = write all inputs and print the commands, do not run qcd1
set -euo pipefail
: "${START:?set START}" "${STREAM:?set STREAM}" "${SEED:?set SEED}" "${NTR:?set NTR}"
DCNFG=${DCNFG:-2}; RAMP=${RAMP:-0}; DRYRUN=${DRYRUN:-0}
NPROCS=${NPROCS:-64}
LAUNCH=${LAUNCH:-"srun --cpu-bind=cores -n $NPROCS"}
HERE=${SLURM_SUBMIT_DIR:-$PWD}
cd "$HERE"
if [ "$DRYRUN" != 1 ] && command -v module >/dev/null 2>&1; then
  module purge
  module load 2025 GCC/14.3.0 OpenMPI/5.0.8
fi
QCD1=${QCD1:-$HERE/openqcd64/main/qcd1}
[ -x "$QCD1" ] || { echo "missing $QCD1 (run build.sh)"; exit 1; }
[ $((NTR % DCNFG)) -eq 0 ] || { echo "NTR must be a multiple of DCNFG"; exit 1; }
[ -f "$START" ] || { echo "START $START not found"; exit 1; }
[ "$(stat -c %s "$START")" = 382205976 ] || { echo "START has the wrong size for 48x24^3"; exit 1; }
R=$HERE/runs/$STREAM
[ ! -e "$R" ] || { echo "$R exists; choose a new STREAM name"; exit 1; }
mkdir -p "$R/init"
cp "$START" "$R/init/start_cnfg"
sha256sum "$R/init/start_cnfg" | tee "$R/init/start_cnfg.sha256"
export OMP_NUM_THREADS=1

mkinput() { # name dir initdir initname kappa ntr seed
  mkdir -p "$2"/{log,dat,cnfg}
  sed -e "s|@NAME@|$1|; s|@DIR@|$2|g; s|@INIT@|$3|; s|@SEED@|$7|; s|@NTR@|$6|; s|@DCNFG@|$DCNFG|;
          s|@NS0@|${NS0:-2}|; s|@NS1@|${NS1:-20}|; s|@NCR@|${NCR:-3}|; s|^kappa        0.13270|kappa        $5|" \
      "$HERE/Em1like.in.template" > "$2/$1.in"
  grep -q '@' "$2/$1.in" && { echo "unsubstituted placeholder in $2/$1.in"; exit 1; } || true
}
runqcd1() { # name dir initname
  echo "$(date -Is) $LAUNCH $QCD1 -i $2/$1.in -c $3"
  [ "$DRYRUN" = 1 ] && return 0
  ( cd "$(dirname "$QCD1")" && rm -f STARTUP_ERROR &&
    $LAUNCH "$QCD1" -i "$2/$1.in" -c "$3" > "$2/stdout.txt" 2>&1 ) || {
    echo "qcd1 $1 failed"; tail -20 "$2/stdout.txt"; cat "$(dirname "$QCD1")/STARTUP_ERROR" 2>/dev/null; exit 1; }
}
echo "start $(date -Is) host $(hostname)"
idir=$R/init; iname=start_cnfg
if [ "$RAMP" = 1 ]; then
  mkinput ramp "$R/ramp" "$idir" "$iname" 0.13000 2 $((SEED+7))
  runqcd1 ramp "$R/ramp" "$iname"
  idir=$R/ramp/cnfg; iname=rampn1
  [ "$DRYRUN" = 1 ] || [ -f "$idir/$iname" ] || { echo "ramp produced no config"; exit 1; }
fi
mkinput "$STREAM" "$R/prod" "$idir" "$iname" 0.13270 "$NTR" "$SEED"
runqcd1 "$STREAM" "$R/prod" "$iname"
echo "end $(date -Is)"
if [ "$DRYRUN" != 1 ]; then
  ( cd "$R/prod/cnfg" && sha256sum ${STREAM}n* > SHA256SUMS && cat SHA256SUMS )
  grep -E "^Trajectory|^dH|^Average plaq|^Acceptance|^Time per" "$R/prod/log/$STREAM.log" | tail -10
fi
