#!/bin/bash
# Overlay only the pinned GPU271 research kit, never a production tree.
set -euo pipefail
src=$(realpath "$(dirname "$0")")
export LC_ALL=C
archive=$(realpath "$1")
dest=$(realpath "$2")
echo "13f43f1047df745a4a2380d2884ef345ba9d75a6680f323be00032f998d1a39e  $archive" | sha256sum -c
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
tar -xzf "$archive"
mv gpu271 gpu273
cd gpu273
sha256sum --quiet -c SHA256SUMS
mkdir flow-src
cp "$src"/{build.sh,generate.py,flow.cuh} flow-src/
sed -i 's/0x526608/0x52660d/g; s/0x526609/0x52660e/g' base/fields.rs challenge.py slices.py README.md
sed -i '/^for v in edge crest/c\bash compile271.sh crest\nbash flow-src/build.sh flow' build.sh
sed -i 's/bi271-/bi273-/g' submit.sh
sed -i 's/GPU271/GPU273/;s/"shift","edge","crest"/"crest","flow"/' trials.py
sed -i '/^    "GPU[0-9]/d; /^    "EDGE12"/d;
    s/CREST12/FLOW/g; s/PAIR12/CREST12/g; s/"CREST12": "shift"/"CREST12": "crest"/;
    s/"FLOW": "crest"/"FLOW": "flow"/; s/m in ("CREST12", "EDGE12", "FLOW")/m in VARIANTS/;
    s/f"Z{f}l{k}"/f"Y{f}l{k}"/' challenge.py
sed -i 's/CREST12/FLOW/g;s/crest/flow/g;
    /mass = sys.argv\[1\]/a\    require(mass == "light", "Light only")
' slices.py
sed -i 's/CREST12/FLOW/g; s/len(plan), 48/len(plan), 30/; s/i % 8/i % 5/;
    s/len(positions), 8/len(positions), 5/; s/mean(pos), 4.5/mean(pos), 3/' regression.py
sed -i 's/GPU271 Light:/GPU273 Light: flow-src over GPU271;/' REVISION
sed -i 's/GPU271/GPU273/g; s/gpu271/gpu273/g; s/CREST12/FLOW/g;
    s/eight methods/five methods/;s/48 matched/30 matched/;s/4\.5\./3./;
    s/shift, edge and crest/shift, crest and flow/;
    /^In the source tree,/,/^It verifies/d;s/^a temporary copy. //;
    /^Always report GPU8/c\Require a separate lead vs CREST12. No post-selection.
    /^- GPU8/,/selected after local screening/c\- CREST12: paired polynomial with BiCGStab.\n- FLOW: direct paired corrections, 44-pair cap, no inner dot products.\n  GPU12 selects both. FLOW mv counts K, not degree-12 applications.
' README.md
find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
cd ..
tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner -czf "$dest" gpu273
sha256sum "$dest"
if [[ $(basename "$dest") == pleiades-gpu273.tar.gz ]]; then
    cd "$(dirname "$dest")"
    sha256sum pleiades-gpu273.tar.gz > pleiades-gpu273.tar.gz.sha256
    read -r hash _ < pleiades-gpu273.tar.gz.sha256
    sed "s/@SHA@/$hash/g;s/@ID@/${hash:0:16}/g" "$src/windows.txt.in" >gpu273-windows.txt
fi
