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
cd "$tmp/gpu275"
export PATH="$tmp/bin:$PATH"
test "$(command -v sbatch)" = "$tmp/bin/sbatch"
if bash submit.sh; then echo "accepted default submission"; exit 1; fi
test ! -e submitted && test ! -e "$HOME/submissions"
cat > "$tmp/bin/git" <<'STUB'
#!/bin/bash
case "$*" in
    ls-remote*) printf '%s\tHEAD\n%s\trefs/heads/develop\n' "$HEAD_PIN" "$HEAD_PIN";;
    *"rev-parse HEAD") cat QUDA_REVISION;;
    *"status --porcelain"*) echo "${DIRTY:-}";;
    *) exit 2;;
esac
STUB
chmod +x "$tmp/bin/git"
export HEAD_PIN=0000000000000000000000000000000000000000
if bash submit.sh --screen-only; then echo "accepted stale QUDA"; exit 1; fi
HEAD_PIN=$(cat QUDA_REVISION)
if DIRTY=' M solver.cpp' bash submit.sh --screen-only; then echo "accepted dirty QUDA"; exit 1; fi
test ! -e submitted && test ! -e "$HOME/submissions"
bash submit.sh --screen-only
if bash submit.sh --screen-only; then echo "not idempotent"; exit 1; fi
test "$(wc -l < "$HOME/submissions")" = 3
test "$(cat submitted/slice-light)" = 4002
grep -F -- "--dependency=afterok:4001 --kill-on-invalid-dep=yes gpu.sbatch slice-light" "$HOME/submissions"
test "$(cat submitted/slice-charm)" = 4003
grep -F -- "--dependency=afterok:4001 --kill-on-invalid-dep=yes gpu.sbatch slice-charm" "$HOME/submissions"
if bash collect.sh; then echo "accepted incomplete job"; exit 1; fi
test ! -e evidence.tar.gz
echo 'PASS offline submission test'
