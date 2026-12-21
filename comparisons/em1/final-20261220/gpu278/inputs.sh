#!/bin/bash
# Gauge fields and eigenvectors, then inputs.sha256 with what was really used.
# Fields and the random basis must match the recorded hashes. Eigenvector files reproduce bit for bit on our hosts, but a
# different libm may change a last digit: then the independent checker decides, and the new hash is recorded.
set -euo pipefail
if [[ $1 == local ]]; then
    n=8 fields=(0x526600 0x527601 0x527602) em1=(0x526600 0x527601 0x527602)
    bin/fields local
else
    n=24 fields=(0x526601 0x527641 0x527642) em1=(em1-t30 em1-t48 em1-t58)
    bin/fields
    for f in "${em1[@]}"; do test -s "$f" || { echo "missing field $f"; exit 1; }; done
fi
bin/basis "$n"
expect=inputs$n.sha256
grep -v ' laph-' "$expect" | sha256sum --quiet -c -
for f in "${em1[@]}"; do
    bin/laph "$f" "$n" 200 "laph-$f" "${LAPH_THREADS:-16}" > "laph-$f.log" 2>&1
    if grep " laph-$f\$" "$expect" | sha256sum --quiet -c - 2> /dev/null; then
        echo "LAPH MATCH $f"
    else
        bin/check_laph "$f" "$n" 200 "laph-$f" "${LAPH_THREADS:-16}" 0 > "check-$f.log" 2>&1 || { tail -3 "check-$f.log"; exit 1; }
        grep -Fxq PASS "check-$f.log"
        echo "LAPH CHECKED $f"
    fi
done
names=("${fields[@]}" "basis$n")
for f in "${em1[@]}"; do [[ " ${names[*]} " == *" $f "* ]] || names+=("$f"); names+=("laph-$f"); done
sha256sum "${names[@]}" > inputs.sha256
