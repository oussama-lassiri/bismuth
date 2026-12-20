#!/bin/bash
# New field after selection: test only Crest and the incumbent Pair12.
set -euo pipefail
here=$(dirname "$0")
sha256sum 0x52660a bin/{crest,shift}/lib269_clean.so > confirm.sha256
for k in 0 1 2; do
    arms=(shift crest)
    if [ "$k" = 1 ]; then arms=(crest shift); fi
    for variant in "${arms[@]}"; do
        bash "$here/local_visit.sh" "$variant" 24 0x52660a 12 "Q$k" "$((9+8*k))"
    done
done
sha256sum --quiet -c confirm.sha256
