#!/bin/bash
# Add diagnostics to a released GPU276 kit. Leave the scored implementation and roster intact.
set -euo pipefail
export LC_ALL=C
out=$(realpath -m "${1:?output directory}")
mkdir -p "$out"
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
bash ../package.sh "$work" > "$work/base-release.log"
tar -xzf "$work/pleiades-gpu276.tar.gz" -C "$work"
kit="$work/gpu276"
mkdir "$kit/ablation"
cp *.cpp *.cu *.cuh *.inc *.py *.sbatch compile.sh run.sh README.md "$kit/ablation/"
sed 's/gpu273/gpu276/g;s/pleiades-gpu276.tar.gz/pleiades-gpu276-plus.tar.gz/g;s/gpu276-evidence/gpu276-plus-evidence/g;s/DECISION|COMPLETE|SLICE_SECONDS/SCREEN_ONLY|COMPLETE|SECONDS|PAIRED|CONTROL|ABLATION|REJECTED/' ../../gpu273/windows.txt.in > "$work/launcher"
cd "$kit"
sha256sum --quiet -c SHA256SUMS
cat >> submit.sh <<'END'
submit ab-build --dependency="afterok:$prep" --kill-on-invalid-dep=yes ablation/build.sbatch
submit ab-screen --dependency="afterok:$job" --kill-on-invalid-dep=yes ablation/screen.sbatch
END
cat >> replay.sh <<'END'
if [[ -f ab-screen.sha256 ]]; then
    sha256sum --quiet -c ab-screen.sha256
    grep -Fxq "$(sha256sum ab-results/modes.log | cut -d' ' -f1)  ab-bin/modes24.log" ab-build.sha256
    python3 -B ablation/report.py
else
    echo "NO ABLATION: primary results only"
fi
END
sed -i '/^bash replay.sh$/i\
for phase in ab-build ab-screen; do\
    log="$phase-$(cat "submitted/$phase").log"\
    grep -Fxq "PASS $phase" "$log" || { echo "Not complete: $phase. For primary results only: bash replay.sh"; exit 1; }\
    files+=("$log" "$phase.sha256")\
done\
test -s ab-screen.sha256\
files+=(ab-results)' collect.sh
sed -i '1iThis combined kit uses pleiades-gpu276-plus.tar.gz + gpu276-plus-windows.txt and adds two independent jobs to the seven below. See ablation/README.md.' README.md
for f in *.sh ablation/{*.sh,*.sbatch}; do bash -n "$f"; done
find . -type f -exec chmod 644 {} +
find . -type d -exec chmod 755 {} +
find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
sha256sum --quiet -c SHA256SUMS
cd ..
tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner -czf "$out/pleiades-gpu276-plus.tar.gz" gpu276
cd "$out"
sha256sum pleiades-gpu276-plus.tar.gz | tee pleiades-gpu276-plus.tar.gz.sha256
read -r hash _ < pleiades-gpu276-plus.tar.gz.sha256
sed "s/@SHA@/$hash/g;s/@ID@/${hash:0:16}/g" "$work/launcher" > gpu276-plus-windows.txt
