# A100 replay for manager 263

This is **not** the earlier supervisor job. It asks for one A100 and 16 CPU cores for up to 20 minutes, excluding the queue. It does not modify existing jobs. It uses generated examples, not production data.

Save `pleiades-manager.tar.gz` in your Windows Downloads folder. Paste into Windows PowerShell:

```powershell
$cluster = '<user>@<pleiades-login-node>'
$file = Join-Path $HOME 'Downloads\pleiades-manager.tar.gz'
if ((Get-FileHash -Algorithm SHA256 $file).Hash -ne 'dcb7e6f2e0385119f6f07527ed82d1cab81ba7523451085b7e258b9af6c0ee0f') { throw 'Download missing or changed' }
scp $file "${cluster}:~/pleiades-manager.tar.gz"
if ($LASTEXITCODE -eq 0) { ssh $cluster }
```

Once logged into PLEIADES, paste:

```bash
bash <<'MANAGER'
set -euo pipefail
cd "$HOME"
echo 'dcb7e6f2e0385119f6f07527ed82d1cab81ba7523451085b7e258b9af6c0ee0f  pleiades-manager.tar.gz' | sha256sum -c
work=$(mktemp -d "$HOME/manager263.XXXXXXXX")
tar -xzf pleiades-manager.tar.gz -C "$work"
cd "$work/manager"
sha256sum --quiet -c SHA256SUMS
job=$(sbatch --parsable --output="$HOME/bi-manager-%j.log" profile.sbatch)
job=${job%%;*}
echo "$job" > "$HOME/bi-manager-jobid"
echo "Job $job. Log: $HOME/bi-manager-$job.log"
squeue -u "$USER" -o '%.18i %.18j %.10T %.10M %R'
MANAGER
```

To see the results, from any PLEIADES directory:

```bash
job=$(cat "$HOME/bi-manager-jobid")
sacct -X -j "$job" -o JobID,State,ExitCode,Elapsed,NodeList
log="$HOME/bi-manager-$job.log"
if test -f "$log"; then
    grep -E '^(GENERATED|TEAM MEDIAN|STAFF MEDIAN|MANAGER|PEER|STAFF PASS|SUPERVISOR PASS)' "$log"
    tail -10 "$log"
fi
```

Expect two MANAGER PASS lines, two SUPERVISOR PASS lines, PEER PASS, STAFF PASS and MANAGER COMPLETE. PEER tests two independent processes on one host. It does not test two physical nodes or shared-storage performance.
