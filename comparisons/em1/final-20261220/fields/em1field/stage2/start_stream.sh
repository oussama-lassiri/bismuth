#!/bin/bash
# start_stream.sh <s> [extra qcd1 options]: launch qcd1 for stream s (16 ranks, CPUs 0-15, nice 10), detached.
D=/home/oussama/.t3/scratch/bismuth-coordinator/persistent/gpu277/em1field
s=$1; shift
R=$D/stage2/s$s
export PATH=$HOME/.local/opt/mpich/bin:$PATH OMP_NUM_THREADS=1
cd $D/openqcd16/main
echo "$(date -Is) start stream $s: qcd1 -i $R/Em1like_s$s.in $*" >> $R/launch.log
setsid nohup nice -n 10 mpirun -n 16 taskset -c 0-15 ./qcd1 -i $R/Em1like_s$s.in "$@" > $R/stdout.$(date +%H%M%S).txt 2>&1 < /dev/null &
