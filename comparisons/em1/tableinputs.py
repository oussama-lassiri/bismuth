"""Feed the first timed baseline into the CPU verifier without modifying raw GPU output."""
from pathlib import Path
import sys,json,hashlib,subprocess
from gpucheck import matrices, require
root=Path(sys.argv[1])
m=json.loads((root/'inputs.json').read_text())
require((m['bc'],m['mass'],m['sources'])==('per','charm',[16,24]),'requires both periodic charm slices')
with open('original/table/bench_openblas','rb') as f:
    require(hashlib.file_digest(f,'sha256').hexdigest()==m['runner'],'different generator build')
data=root/'for-cpu'
data.mkdir()
for t in m['sources']:
    name=f'tau_per_charm_nev200_t{t}.bin'
    selected=root/'2-original'/name
    print(name,matrices(root/'0-audit_base'/name,selected))
    (data/name).symlink_to(selected.resolve(strict=True))
with (data/'prep.log').open('x') as out:
    subprocess.run(['original/table/bench_openblas','prep','--nev','200','--tsrc','16','--tsnk','24','--cnfg','fields',
                    '--gen1300','0','--data',str(data)],stdout=out,stderr=subprocess.STDOUT,check=True)
with (data/'sources.sha256').open('x') as log:
    for p in sorted(data.rglob('*.bin')):
        with p.open('rb') as f:
            print(hashlib.file_digest(f,'sha256').hexdigest(),' ',p.relative_to(data),sep='',file=log)
print('CPU --data directory',data.resolve())
