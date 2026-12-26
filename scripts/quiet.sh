#!/usr/bin/env bash
# Runs a measurement once, at a quiet moment, instead of again and again on a busy computer:
#   scripts/quiet.sh scripts/gate_mt.sh
# Waits until the other programs have used less than QUIET_CPUS (1) processors for QUIET_SECONDS (20), and then starts
# the command. Gives up after a busy sample that ends later than QUIET_WAIT (3600) seconds. Afterwards it says how much
# the others used meanwhile.
# Exit status: that of the command, or 75 if the computer never became quiet; then nothing was started. Linux only.
set -uo pipefail
(( $# )) || { sed -n '2,7s/^# \?//p' "$0"; exit 2; }
limit=${QUIET_CPUS:-1} span=${QUIET_SECONDS:-20} patience=${QUIET_WAIT:-3600}
hz=$(getconf CLK_TCK)
busy() { awk '/^cpu /{print $2 + $3 + $4 + $7 + $8 + $9}' /proc/stat; }       # ticks of all programs since the start
own() { awk '{sub(/.*\) /, ""); print $12 + $13 + $14 + $15}' "/proc/$$/stat"; } # ticks of this script and what it ran
now() { awk '{print $1}' /proc/uptime; }
cpus() { awk -v b="$1" -v t="$2" -v hz="$hz" 'BEGIN{c = b / hz / t; if (c < 0) c = 0; printf "%.2f", c}'; }
less() { awk -v a="$1" -v b="$2" 'BEGIN{exit !(a < b)}'; }

begin=$(now)
while :; do
    b=$(busy) t=$(now)
    sleep "$span"
    used=$(cpus $(( $(busy) - b )) "$(awk -v a="$(now)" -v b="$t" 'BEGIN{print a - b}')")
    less "$used" "$limit" && break
    if ! less "$(awk -v a="$(now)" -v b="$begin" 'BEGIN{print a - b}')" "$patience"; then
        echo "QUIET: gave up, other programs still use $used processors" >&2; exit 75
    fi
done
echo "QUIET: start, other programs used $used processors in the last $span s" >&2
b=$(busy) o=$(own) t=$(now)
"$@"
status=$?
used=$(cpus $(( $(busy) - b - $(own) + o )) "$(awk -v a="$(now)" -v b="$t" 'BEGIN{print a - b + 0.01}')")
if less "$used" "$limit"; then verdict=undisturbed; else verdict=DISTURBED; fi
echo "QUIET: $verdict, other programs used $used processors on average meanwhile" >&2
exit $status
