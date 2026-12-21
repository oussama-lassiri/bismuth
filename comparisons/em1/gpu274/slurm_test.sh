#!/bin/bash
# Offline submission contract test. No Slurm commands leave this sandbox.
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export HOME=$tmp
mkdir -p "$tmp/bi-rivals.iGFcScNE/quda-build/tests" "$tmp/bin"
touch "$tmp/bi-rivals.iGFcScNE/quda-build/tests/invert_test"
chmod +x "$tmp/bi-rivals.iGFcScNE/quda-build/tests/invert_test"
cat > "$tmp/bin/sbatch" <<'STUB'
#!/bin/bash
echo "$@" >> "$HOME/submissions"
echo "$((4000+$(wc -l < "$HOME/submissions")));mock"
STUB
chmod +x "$tmp/bin/sbatch"
tar xzf "$1" -C "$tmp"
cd "$tmp/gpu274"
export PATH="$tmp/bin:$PATH"
test "$(command -v sbatch)" = "$tmp/bin/sbatch"
bash submit.sh
if bash submit.sh; then echo "not idempotent"; exit 1; fi
test "$(wc -l < "$HOME/submissions")" = 5
for m in light charm; do
    prep=$(cat submitted/prep)
    r=$(cat "submitted/rank-$m")
    grep -F -- "--dependency=afterok:$prep --kill-on-invalid-dep=yes gpu.sbatch rank-$m" "$HOME/submissions"
    grep -F -- "--dependency=afterok:$r --kill-on-invalid-dep=yes gpu.sbatch slice-$m" "$HOME/submissions"
    python3 -B regression.py "$m" GuardTests.test_schedule
done
if bash collect.sh; then echo "accepted incomplete job"; exit 1; fi
test ! -e evidence.tar.gz
echo 'PASS offline submission test'
