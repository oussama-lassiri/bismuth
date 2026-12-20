"""Local destructive test, confined to new private storage and our own child."""
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

root = Path(__file__).resolve().parents[2]
lib = root / "target/rsi/supervisor"
program = [str(lib / "bench_openblas"), "--checkpoint"]
os.environ["LD_LIBRARY_PATH"] = str(lib) + ":" + os.getenv("LD_LIBRARY_PATH", "")
os.environ["BISMUTH_PLATFORM"] = "local-recovery-test"
for key in ("SLURM_ARRAY_TASK_ID", "SLURM_ARRAY_TASK_COUNT", "BISMUTH_WAVE"):
    os.environ.pop(key, None)


def finish(proc):
    log = proc.communicate(timeout=90)[0]
    print(log, end="")
    assert proc.returncode == 0
    return tuple(map(int, re.search(r"completed: (\d+), restored: (\d+)", log).groups()))


def worker(directory, **kwargs):
    return subprocess.Popen([*program, "produce", directory], env={**os.environ, **kwargs},
                            stdout=subprocess.PIPE, text=True)


def check(directory):
    subprocess.run([*program, "verify", directory], check=True, timeout=90)


with tempfile.TemporaryDirectory() as temp:
    temp = Path(temp)
    partial = temp / "partial"
    with worker(partial) as proc:
        try:
            until = time.monotonic() + 60
            while proc.poll() is None and time.monotonic() < until:
                if list(partial.glob("*.bismes")) and list(partial.glob("*.lease/*")):
                    break
                time.sleep(0.001)
        finally:
            proc.kill()
            assert proc.wait() == -9
    saved = len(list(partial.glob("*.bismes")))
    print("INTERRUPTED saved", saved, "live tokens left", len(list(partial.glob("*.lease/*"))))
    assert 0 < saved < 9
    assert finish(worker(partial)) == (9 - saved, saved)
    check(partial)
    assert finish(worker(partial)) == (0, 9)
    record = next(partial.glob("*.bismes"))
    with record.open("r+b") as f:
        f.seek(96)
        byte = f.read(1)[0]
        f.seek(96)
        f.write(bytes([byte ^ 1]))
    assert finish(worker(partial)) == (1, 8)
    check(partial)
    together = temp / "pair"
    pair = [worker(together, SLURM_ARRAY_TASK_COUNT="2", SLURM_ARRAY_TASK_ID=str(i))
            for i in range(2)]
    assert sum(finish(p)[0] for p in pair) == 9
    check(together)
    print("RECOVERY PASS (generated fixture, two local processes)")
