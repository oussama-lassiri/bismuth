#!/bin/bash
# Exercise the packaged entry points, never a real scheduler or Git remote.
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export HOME=$tmp
old=$HOME/bi-rivals.iGFcScNE
mkdir -p "$old/quda-build/cmake" "$tmp/bin"
touch "$old/eigen.tar.bz2" "$old/quda-build/cmake/CPM_0.40.2.cmake"
cat > "$tmp/bin/sbatch" <<'STUB'
#!/bin/bash
echo "$*" >> "$HOME/submissions"
echo "$((4000+$(wc -l < "$HOME/submissions")));mock"
STUB
cat > "$tmp/bin/git" <<'STUB'
#!/bin/bash
case "$*" in
    ls-remote*) test "$HEAD_PIN" != offline || exit 1
        printf '%s\tHEAD\n%s\trefs/heads/develop\n' "$HEAD_PIN" "$HEAD_PIN";;
    *"rev-parse HEAD") cat QUDA_REVISION;;
    *"status --porcelain"*) echo "${DIRTY:-}";;
    *"cat-file -e"*) exit 0;;
    *) exit 2;;
esac
STUB
for tool in squeue sacct; do printf '#!/bin/bash\necho "$*"\n' > "$tmp/bin/$tool"; done
chmod +x "$tmp/bin"/*
tar xzf "$1" -C "$tmp"
cd "$tmp/gpu276"
export PATH="$tmp/bin:$PATH"
for tool in git sbatch squeue sacct; do test "$(command -v "$tool")" = "$tmp/bin/$tool"; done
if HEAD_PIN=offline bash submit.sh; then echo 'accepted failed lookup'; exit 1; fi
if HEAD_PIN=0000000000000000000000000000000000000000 bash submit.sh; then echo 'accepted stale pin'; exit 1; fi
HEAD_PIN=$(cat QUDA_REVISION)
export HEAD_PIN
if DIRTY=' M solver.cpp' bash submit.sh; then echo 'accepted dirty QUDA'; exit 1; fi
test ! -e submitted
test ! -e "$HOME/submissions"
bash submit.sh
bash submit.sh
count=7
if test -f ablation/screen.sbatch; then
    count=9
    test "$(cat submitted/ab-build)" = 4008
    test "$(cat submitted/ab-screen)" = 4009
    sed -n '8p' "$HOME/submissions" | grep -F -- "--dependency=afterok:4001 --kill-on-invalid-dep=yes ablation/build.sbatch"
    sed -n '9p' "$HOME/submissions" | grep -F -- "--dependency=afterok:4008 --kill-on-invalid-dep=yes ablation/screen.sbatch"
fi
test "$(wc -l < "$HOME/submissions")" = "$count"
test "$(cat submitted/prep)" = 4001
for mass in light charm; do
    for i in 0 1 2; do
        pred=4001
        if test "$i" != 0; then pred=$(cat "submitted/$mass-0"); fi
        job=$(cat "submitted/$mass-$i")
        sed -n "$((job-4000))p" "$HOME/submissions" | grep -F -- "--dependency=afterok:$pred --kill-on-invalid-dep=yes gpu.sbatch $mass $i"
    done
done
if bash collect.sh; then echo "accepted incomplete job"; exit 1; fi
test ! -e evidence.tar.gz
echo 'PASS offline submission test'
