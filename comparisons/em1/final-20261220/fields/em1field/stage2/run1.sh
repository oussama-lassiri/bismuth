#!/bin/bash
# run1.sh <stream_dir> <name> <init_dir> <init_name> <kappa> <ntr> <seed> <NS0> <NS1> <tau> [dcnfg] [extra qcd1 opts]
# One qcd1 run (16 ranks, CPUs 0-15, nice 10), blocking.
D=/home/oussama/.t3/scratch/bismuth-coordinator/persistent/gpu277/em1field
S=$1 name=$2 idir=$3 iname=$4 kap=$5 ntr=$6 seed=$7 ns0=$8 ns1=$9 tau=${10} dc=${11:-2}; shift 11; extra="$*"
R=$S/$name; mkdir -p $R/{log,dat,cnfg}
sed -e "s|@NAME@|$name|; s|@DIR@|$R|g; s|@INIT@|$idir|; s|@SEED@|$seed|; s|@NTR@|$ntr|; s|@DCNFG@|$dc|;
        s|@NS0@|$ns0|; s|@NS1@|$ns1|; s|@NCR@|3|; s|^kappa        0.13270|kappa        $kap|; s|^tau          2.0|tau          $tau|" \
    $D/stage2/Em1like.in.template > $R/$name.in
export PATH=$HOME/.local/opt/mpich/bin:$PATH OMP_NUM_THREADS=1
echo "$(date -Is) start $name kappa=$kap tau=$tau ns0=$ns0 ns1=$ns1 ntr=$ntr seed=$seed init=$idir/$iname $extra" >> $S/stream.log
cd $D/openqcd16/main
nice -n 10 mpirun -n 16 taskset -c 0-15 ./qcd1 -i $R/$name.in -c $iname $extra > $R/stdout.txt 2>&1
rc=$?
echo "$(date -Is) end $name exit $rc" >> $S/stream.log
exit $rc
