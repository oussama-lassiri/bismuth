#!/bin/bash
# stream.sh <s> <start_cnfg> <seed>
# Runs a kappa ramp (thermalization only, 2 trajectories per kappa at beta=5.3, csw=1.9095187)
# from a quenched start, then the Em1 production run at kappa=0.13270 (qcd1, 16 ranks on CPUs 0-15).
D=/home/oussama/.t3/scratch/bismuth-coordinator/persistent/gpu277/em1field
s=$1; START=$2; SEED=$3
RAMP=${RAMP:-"0.12900 0.13050 0.13150 0.13220"}
NTR=${NTR:-400}
export PATH=$HOME/.local/opt/mpich/bin:$PATH OMP_NUM_THREADS=1
S=$D/stage2/s$s; mkdir -p $S
prev=$START; k=0
run() { # name dir init_dir init_name kappa ntr seed
  local name=$1 R=$2 init=$3 iname=$4 kap=$5 ntr=$6 seed=$7
  mkdir -p $R/{log,dat,cnfg}
  sed -e "s|@NAME@|$name|; s|@DIR@|$R|g; s|@INIT@|$init|; s|@SEED@|$seed|; s|@NTR@|$ntr|; s|@DCNFG@|2|;
          s|@NS0@|${NS0:-2}|; s|@NS1@|${NS1:-6}|; s|@NCR@|3|; s|^kappa        0.13270|kappa        $kap|" \
      $D/stage2/Em1like.in.template > $R/$name.in
  echo "$(date -Is) $name kappa=$kap ntr=$ntr seed=$seed init=$init/$iname" >> $S/stream.log
  cd $D/openqcd16/main
  nice -n 10 mpirun -n 16 taskset -c 0-15 ./qcd1 -i $R/$name.in -c $iname > $R/stdout.txt 2>&1
  local rc=$?
  echo "$(date -Is) $name exit $rc" >> $S/stream.log
  return $rc
}
idir=$(dirname $START); iname=$(basename $START)
for kap in $RAMP; do
  k=$((k+1)); name=ramp${s}k$k
  run $name $S/$name $idir $iname $kap 2 $((SEED+k)) || exit 1
  idir=$S/$name/cnfg; iname=$(ls -t $idir | head -1)
done
run Em1like_s$s $S/prod $idir $iname 0.13270 $NTR $SEED
