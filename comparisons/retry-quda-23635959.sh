set -euo pipefail
cd "$HOME/bi-rivals.iGFcScNE"
if test -s quda-retry.id; then cat quda-retry.id; exit 0; fi
src=(quda-run.*/gpu.sbatch)
(( ${#src[@]} == 1 )) || { echo "Expected one original script"; exit 1; }
file=${src[0]}
echo "59802d19e040dbb2bf6f458597dbdf84de6df912de4f8be708ebcf6efef10c57  $file" | sha256sum -c
retry=$(mktemp "$PWD/quda-retry.XXXXXXXX")
sed '/^for tile /,$d' "$file" > "$retry"
cat >> "$retry" <<'FIX'
lib=$(g++ -print-file-name=libstdc++.so.6)
test -f "$lib"
echo "GCC runtime: $lib"
launch=(mpirun -np 1 --bind-to none env "LD_LIBRARY_PATH=$(dirname "$lib"):$LD_LIBRARY_PATH")
"${launch[@]}" ldd "$out/paired_quda" 2>&1 | tee "$out/loader.log"
if grep -q 'not found' "$out/loader.log"; then exit 1; fi
actual=$(awk '$1=="libstdc++.so.6" {print $3; exit}' "$out/loader.log")
test "$actual" -ef "$lib" || { echo "Wrong C++ runtime"; exit 1; }
FIX
sed -n '/^for tile /,$p' "$file" | sed 's/mpirun -np 1 --bind-to none/"${launch[@]}"/' >> "$retry"
bash -n "$retry"
mkdir quda-retry.lock
job=$(sbatch --parsable "$retry" "$PWD/${file%/*}") || { rmdir quda-retry.lock; exit 1; }
job=${job%%;*}
echo "$job" > quda-retry.id
echo "Job $job: $PWD/quda-paired-$job.log"
