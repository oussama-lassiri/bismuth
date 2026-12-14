"""Artificial sparse matrices for the GPU export to CPU input format check."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

p = Path('synthetic-check')
p.mkdir()
runner = Path('original/table/bench_openblas')
meta = dict(bc='per', mass='charm', sources=[16, 24],
            runner=hashlib.sha256(runner.read_bytes()).hexdigest())
(p/'inputs.json').write_text(json.dumps(meta))
for directory in ['0-audit_base', '2-original']:
    (p/directory).mkdir()
    for source in meta['sources']:
        name = p/directory/f'tau_per_charm_nev200_t{source}.bin'
        with name.open('xb') as f:
            f.truncate(491520000)
            for sink in range(48):
                f.seek(sink*10240000)
                f.write(struct.pack('<dd', 1.+sink/16, source/256))
subprocess.run([sys.executable, '-B', 'tableinputs.py', str(p)], check=True)
