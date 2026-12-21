#!/usr/bin/env bash
# usage: run.sh JOB OPENQCD_ARCHIVE, inside a fresh folder with cnfg/Em1Per_n1. JOB: light, em1, charm or em1like.
set -euo pipefail
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 BI_DELIVER=1 BI_PAIR=$PWD BI_RHS=${BI_RHS:-32}
unset PYTHONOPTIMIZE BI_VECTORS BI_SYNC
bundle=$(cd "$(dirname "$0")" && pwd)
# Inputs and answers take several GB per job and can be made again.
trap 'find "$BI_PAIR" -type f -name "Em1Per_n1.s*" -delete' EXIT
# "duet" is the entry that counts. The other Bismuth rows are there to learn from.
mine="duet duet-d2 duet-2t"
case $1 in
    light) mass=light; export BI_CSW=1.769; rivals="deflated sap" ;;
    em1) mass=em1; export BI_CSW=1.769; rivals="sap3 sap deflated12" ;;
    charm) mass=charm; export BI_CSW=1.769; rivals="sap sap3" ;;
    em1like) mass=em1; export BI_CSW=1.9095187 BI_VECTORS=${VECTORS:-$bundle/../em1-vectors} BI_TIME=${BI_TIME:-36}; rivals="sap3 sap deflated12 deflated" ;;
    *) exit 2 ;;
esac
bash "$bundle/kit/build.sh" . "$bundle/src"
sha256sum bench_openblas
rustc --edition 2021 --test -O "$bundle/src/lib.rs" -A warnings -o tests
./tests dirac --test-threads=1
python3 "$bundle/kit/rival.py" "$2" "$BI_SIZE" || { tail -25 make.log; exit 1; }
python3 -u "$bundle/kit/paired.py" "$mass" "${BI_ROUNDS:-3}" $mine $rivals
