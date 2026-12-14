"""Reconcile every solver decision with the residual on the binary-scaled problem."""
import csv,math
from pathlib import Path
def read(name):
    return list(csv.DictReader(Path(name).open()))
base=read('reuse-tiny.csv')
new=read('scale-tiny.csv')
assert len(base)==len(new)==60
for b,n in zip(base,new):
    assert [b[k] for k in ('mass','mantissa_bit','method')]==[n[k] for k in ('mass','mantissa_bit','method')]
    assert float(n['zero_relative'])==1.0
    check=float(n['scaled_check_rel'])
    assert math.isfinite(check) and check==float(n['reported_rel'])
    assert (check<=1e-10)==(n['converged']=='true')
for name,data in [('previous',base),('scale',new)]:
    print(name,'nonfinite_zero_residual',sum(not math.isfinite(float(r['zero_relative'])) for r in data),
          'met_tolerance',sum(r['converged']=='true' for r in data))
ordinary=read('scale-ordinary.csv')
assert len(ordinary)==30
for count in ('1','2','7','9','16'):
    for bc in ('true','false'):
        group=[r for r in ordinary if r['nrhs']==count and r['open']==bc]
        assert {r['tag'] for r in group}=={'original','reuse','scale'}
        for key in ('solution_sha256','residual','matvecs','restarts'):
            assert len({r[key] for r in group})==1
print('10 ordinary groups unchanged')
