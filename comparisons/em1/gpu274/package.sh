#!/bin/bash
# Apply only to the exact, pre-audited GPU273 archive.
set -euo pipefail
export LC_ALL=C
src=$(realpath "$(dirname "$0")")
archive=$(realpath "$1")
out=$(realpath "$2")
echo "a687660900dba2eff7c4d256c0624bb1cad636f25ca25a8799ef326c084a8082  $archive" | sha256sum -c
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
tar xzf "$archive"
mv gpu273 gpu274
cd gpu274
sha256sum --quiet -c SHA256SUMS
mkdir duet-src
cp "$src"/{cycle.cuh,duet.cuh,engine.sh} duet-src/
cp "$src"/{challenge.py,plan.py,README.md} .
sed -i 's/0x52660d/0x52662a/g;s/0x52660e/0x52662b/g' base/fields.rs slices.py
sed -i '/^bash flow-src\/build.sh flow/a bash duet-src/engine.sh' build.sh
sed -i "s/0x52660? basis8/0x526600 0x52662a 0x52662b basis8/" build.sh
sed -i 's/GPU273/GPU274/;s/"crest","flow"/"duet","flow"/;s/startswith("smoke")/startswith(("smoke", "test-"))/' trials.py
sed -i 's/FLOW/DUET/g;s|"\/bin/flow/|"/bin/duet/|;s/"flow"/"duet"/g;
 s/parse(lines, method, audit)/parse(lines, method, audit, mass)/;
 s/\["degree"\] == 12/["degree"] == (6 if mass == "charm" else 12)/;
 s/args\[3\] = "GPU12"/args[3] = "GPU6" if mass == "charm" else "GPU12"/;
 s/parse(lines, method, k < 0)/parse(lines, method, k < 0, mass)/;
 s/splitlines(), method, k < 0$/splitlines(), method, k < 0, mass/;
 s/median(ratios) < 1)/median(ratios) < 1, "half_time", median(ratios) <= .5)/;
 s/require(mass == "light", "Light only")/require(mass in MASSES, "mass")/' slices.py
sed -i '/^    def test_schedule/,/^    def test_solver/{ /^    def test_solver/!d; }
 s/from challenge import schedule/from challenge import schedule, actual, VARIANTS\nimport sys\nmass = sys.argv.pop(1) if __name__ == "__main__" else "light"/;
 s/schedule(True)/schedule(mass, True)/;s/Path("smoke")/Path("test-"+mass)/;
 s/actual = m if .*/code = actual(mass, m)/;s/method=actual/method=code/;s/if m == "MG"/if m not in VARIANTS/;
 s/("FLOW", "MG")/("DUET", "MG" if mass == "light" else "BiCGStab")/;
 s/smoke-light/smoke-{mass}/;s/parse(lines, m, True)/parse(lines, m, True, mass)/g;
 s/], m, True)/], m, True, mass)/;s/== "FLOW"/== "DUET"/' regression.py
sed -i '/^    def test_solver/e cat '"$src"'/schedule_test.inc' regression.py
sed -i 's/^phase=\$1$/phase=$1; mass=${phase#*-}/;
 s/^    rank) folders=.*/    rank-light|rank-charm) folders=("test-$mass" "smoke-$mass" "$phase") ;;/;
 s/^    slice-light)/    slice-light|slice-charm)/;
 s/= rank;/= "rank-$mass";/;s/challenge.py /challenge.py "$mass" /g;
 s/slices.py light/slices.py "$mass"/g;s/regression.py$/regression.py "$mass"/' gpu.sbatch
sed -i '/^submit rank/,$d;s/bi273-/bi274-/g' submit.sh
cat >>submit.sh <<'SH'
prep=$job
for mass in light charm; do
    submit "rank-$mass" --dependency="afterok:$prep" --kill-on-invalid-dep=yes gpu.sbatch "rank-$mass"
    submit "slice-$mass" --dependency="afterok:$job" --kill-on-invalid-dep=yes gpu.sbatch "slice-$mass"
done
SH
sed -i 's/prep rank slice-light/prep rank-light rank-charm slice-light slice-charm/;
 s/smoke smoke-light rank slice-light/test-{light,charm} smoke-{light,charm} rank-{light,charm} slice-{light,charm} duet-src/' collect.sh status.sh
sed -i 's/phase in rank slice-light/phase in rank-light rank-charm slice-light slice-charm/;
 /^python3 -B challenge.py smoke/i for mass in light charm; do
 s/challenge.py /challenge.py "$mass" /g;s/slices.py light/slices.py "$mass"/g;s/regression.py$/regression.py "$mass"/;
 $a done' replay.sh
echo 'GPU274 Duet over GPU273: duet-src/engine.sh replaces private correction only.' >> REVISION
for script in *.sh *.sbatch; do bash -n "$script"; done
python3 -B -c 'from pathlib import Path; [compile(p.read_text(), str(p), "exec") for p in Path(".").glob("*.py")]'
find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
cd ..
tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner -czf "$out" gpu274
cd "$(dirname "$out")"
sha256sum "$(basename "$out")" > "$out.sha256"
read -r hash _ < "$out.sha256"
sed "s/@SHA@/$hash/g;s/@ID@/${hash:0:16}/g;s/gpu273/gpu274/g" "$src/../gpu273/windows.txt.in" > gpu274-windows.txt
cat "$out.sha256"
