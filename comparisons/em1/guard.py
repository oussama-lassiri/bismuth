"""Stop only our own subprocess group if the host becomes short on memory."""
from pathlib import Path
import subprocess,os,signal,time,sys
def available():
    return int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])
name=sys.argv[1]
assert available()>7*1024**2
with open(name+'.usage','x') as out:
    start=time.monotonic()
    p=subprocess.Popen(['bash','oqrun',name,sys.argv[2],sys.argv[3]],start_new_session=True)
    while p.poll() is None:
        free=available()
        print(round(time.monotonic()-start,1),free,file=out,flush=True)
        if free<1450*1024:
            os.killpg(p.pid,signal.SIGTERM)
            p.wait()
            sys.exit('low memory, stopped our comparison')
        time.sleep(.2)
    if p.returncode:sys.exit(p.returncode)
