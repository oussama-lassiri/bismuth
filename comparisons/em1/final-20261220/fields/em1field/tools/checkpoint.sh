#!/bin/bash
# checkpoint.sh <s> : copy the newest saved production config of stream s to em1field/Em1like_<s>,
# write its sha256, and print the HMC / flow summary.
D=/home/oussama/.t3/scratch/bismuth-coordinator/persistent/gpu277/em1field
s=$1; P=$D/stage2/s$s/prod
last=$(ls -t $P/cnfg/prodn* 2>/dev/null | head -1)
[ -n "$last" ] || { echo "no config yet"; exit 1; }
n=${last##*n}; traj=$((2*n))
cp $last $D/Em1like_$s.tmp && mv $D/Em1like_$s.tmp $D/Em1like_$s
( cd $D && sha256sum Em1like_$s > Em1like_$s.sha256 )
echo "Em1like_$s = $last (production trajectory $traj = $((2*traj)) MDU of production, tau=2)"
cat $D/Em1like_$s.sha256
python3 -I $D/tools/hmclog.py $P/log/prod.log | tail -1
python3 -I $D/tools/flow.py $P/dat/prod.ms.dat 663552
