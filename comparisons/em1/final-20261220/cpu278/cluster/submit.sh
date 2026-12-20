#!/bin/bash
# Submit once. Running it again only adds jobs that are missing.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
base=$HOME/bi-rivals.iGFcScNE
sha256sum -c <<HASHES
d7c84e41caea0282dd065bbc62626a0446fae65a1f3530ea1f1a5d75cdfe90de  $base/openQCD-2.4.3.tar.gz
1a0286f297d18a2c30444d75b31296c5f7f8b7a6c05f8fe5bf239c061ef8cb84  $base/pair.yB2FmHhY/cnfg/Em1Per_n1
dd38ff730c1bf1f7f0d93a73cfad693585ad8e4cec16736c25004ecfa776d8f6  ../em1-t38
dff0bd07945a37f13254892ed4f20709991d1ed976aad4077508ebf208f561da  ../em1-vectors
HASHES
free=$(df --output=avail -BG . | tail -1 | tr -dc 0-9)
if test "$free" -lt 60; then echo "Only $free GB free here; four jobs need about 50 GB while they run"; exit 1; fi
sbatch --test-only compare.sbatch em1like
mkdir -p submitted
for job in em1like light em1 charm; do
    if test -s "submitted/$job"; then echo "Already submitted: $job $(cat "submitted/$job")"; continue; fi
    id=$(sbatch --parsable --job-name="cpu278-$job" --output="$PWD/$job-%j.log" compare.sbatch "$job")
    id=${id%%;*}
    [[ $id =~ ^[0-9]+$ ]]
    echo "$id" > "submitted/$job"
    echo "Submitted: $job $id"
done
