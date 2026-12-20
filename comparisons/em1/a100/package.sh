#!/bin/bash
# Export the exact solver revision, not the contents of the working directory.
set -euo pipefail
out=$(realpath "$1")
cd "$(dirname "$0")"
rev=a6025adcb013e7e336016ea53e12cea1e58495c5
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/gpu266/bismuth"
git -C "$(git rev-parse --show-toplevel)" archive "$rev" src gpu > "$tmp/src.tar"
tar -xf "$tmp/src.tar" -C "$tmp/gpu266/bismuth"
cp *.rs *.py *.hpp *.cpp *.inc *.sbatch build.sh submit.sh environment.sh status.sh collect.sh \
    A100-schedule.csv *.md ../../../REVIEW.md "$tmp/gpu266/"
cd "$tmp/gpu266"
printf 'Bismuth revision %s\n' "$rev" > REVISION
sha256sum ../src.tar | awk '{print "source tar SHA-256", $1}' >> REVISION
find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
cd ..
file=pleiades-gpu266.tar.gz
tar --sort=name --owner=0 --group=0 --numeric-owner --mtime=@0 -czf "$out/$file" gpu266
cd "$out"
sha256sum "$file" | tee "$file.sha256"
cat > gpu266-powershell.txt <<'PS'
# Windows PowerShell 5.1. Run this first section ONCE from Windows.
$cluster = '<user>@<pleiades-login-node>'
$file = Join-Path $HOME 'Downloads\pleiades-gpu266.tar.gz'
$sha = 'EXPECTED_DIGEST'
if ((Get-FileHash -Algorithm SHA256 $file).Hash -ne $sha) { throw 'Download missing or changed' }
scp $file "${cluster}:~/pleiades-gpu266.tar.gz"
if ($LASTEXITCODE -eq 0) {
    ssh $cluster 'set -eu; umask 077; cd ~; echo EXPECTED_DIGEST  pleiades-gpu266.tar.gz | sha256sum -c; w=$(mktemp -d ~/gpu266.XXXXXXXX); tar -xzf pleiades-gpu266.tar.gz -C $w; cd $w/gpu266; echo $PWD > ~/gpu266.latest; bash submit.sh'
}

# Status only, from Windows. This section does not submit jobs.
ssh <user>@<pleiades-login-node> 'cd $(cat ~/gpu266.latest) && bash status.sh'

# After jobs finish, run from Windows to retrieve the logs.
ssh <user>@<pleiades-login-node> 'set -eu; cd $(cat ~/gpu266.latest); bash collect.sh; cp evidence.tar.gz ~/gpu266-evidence.tar.gz'
if ($LASTEXITCODE -eq 0) {
    scp <user>@<pleiades-login-node>:~/gpu266-evidence.tar.gz "$HOME\Downloads\gpu266-evidence.tar.gz"
}
PS
sed -i "s/EXPECTED_DIGEST/$(cut -d' ' -f1 "$file.sha256")/g" gpu266-powershell.txt
