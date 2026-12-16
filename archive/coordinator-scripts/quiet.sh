#!/usr/bin/env bash
# quiet.sh [max_busy_cpus=2] [max_wait_s=900]: samples /proc/stat for 2 s, prints how many logical CPUs are busy
# (>50% non-idle) and which; waits (re-sampling every 20 s) until at most max_busy_cpus are busy, then exits 0.
# Exit 3 if it never got quiet within max_wait_s (caller logs the run as noisy). Never touches other processes.
max=${1:-2}; wait_s=${2:-900}; t0=$(date +%s)
sample() { python3 -I - <<'PY'
import time
def rd():
    d={}
    for l in open('/proc/stat'):
        if l.startswith('cpu') and l[3].isdigit():
            f=l.split(); v=list(map(int,f[1:])); d[f[0]]=(sum(v), v[3]+v[4])
    return d
a=rd(); time.sleep(2); b=rd()
busy=[k for k in a if (b[k][0]-a[k][0])>0 and 1-(b[k][1]-a[k][1])/(b[k][0]-a[k][0])>0.5]
print(len(busy), ",".join(sorted(busy,key=lambda s:int(s[3:]))))
PY
}
while true; do
  read n list < <(sample); echo "quiet.sh: $(date +%T) load=$(cut -d' ' -f1 /proc/loadavg) busy_cpus=$n [$list]"
  (( n <= max )) && exit 0
  (( $(date +%s) - t0 > wait_s )) && { echo "quiet.sh: still busy after ${wait_s}s"; exit 3; }
  sleep 20
done
