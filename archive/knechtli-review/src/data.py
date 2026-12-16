from pathlib import Path
import math,csv,json,statistics,hashlib
from statistics import median
from functools import lru_cache
home=Path(__file__).resolve().parents[1]
z=home.parent
p=z/'options325'
f=z/'flow'
rev='e9cf828c495725b863945a401690766962cf9f49'
assert (f/'read/revision.txt').read_text().strip()==rev
def raw(path):return json.loads(path.read_text())
gen=raw(p/'summary.json')
for n in gen:
    dr=p/('calibration/case' if n=='800' else '.')
    for key,v in gen[n].items():
        readings=[];rss=[];work=[]
        for i in [1,2,3]:
            t=dr/'scale'/('24-'+key+'-'+str(i))
            a=list(csv.DictReader(t.with_suffix('.csv').open()))
            assert len(a)==4 and all(int(row['ns'])>0 and float(row['max_absolute'])==0 for row in a)
            readings.append([int(row['ns'])/1e6 for row in a])
            rss.append(int(t.with_suffix('.kib').read_text())/1024)
            work.append(int(a[1]['work_bytes'])/1048576)
            assert t.with_suffix('.out').read_bytes()==(dr/'data'/('expected-'+str(i)+'.bin')).read_bytes()
        v['four']=[sum(rr) for rr in readings]
        v['batch4']=median(v['four'])
        assert median(rss)==v['rss'] and median(work)==v['work']
        assert all(median(rr[1:])==v['rounds'][i] for i,rr in enumerate(readings))
        assert median(v['rounds'])==v['ms'] and median(rr[0] for rr in readings)==v['cold']
for i in range(3):
    assert gen['1300']['Current']['four'][i]>gen['1300']['mkl']['four'][i]
    for k in ('mkl','ob'):
        assert gen['1300']['Current']['rounds'][i]>gen['1300'][k]['rounds'][i]
        assert gen['800']['Current']['rounds'][i]<gen['800'][k]['rounds'][i]
@lru_cache
def group(name):
    if name in gen:return gen[name]
    return raw(f/name/'summary.json')
def ms(name,key,what='ms'):return group(name)[key][what]
def change(name,new,old):return 100*(ms(name,new)/ms(name,old)-1)
def res(name,key,what='ms',digits=2):return f'{ms(name,key,what):.{digits}f}'
def rounds(name,key):
    t=ms(name,key,'rounds');return t if name in gen else [v['median'] for v in t]
def display(name,key):return ', '.join(f'{v:.3f}' for v in rounds(name,key))
def genrss(n,k):return res(n,k,'rss',1)
def field(name,key):
    return {'Exact':'Bismuth','Base':'Earlier Bismuth','Wide':'Bismuth before correction','Current':'Bismuth','mkl':'Intel oneMKL','ob':'OpenBLAS','mkl3':'Intel oneMKL 3M','ob3':'OpenBLAS 3M','HybridBase':'Earlier Bismuth','HybridExact':'Bismuth','intelstd':'Intel oneMKL','openstd':'OpenBLAS','Original':'cuBLAS sum','Cells':'Custom GPU sum','FullOriginal':'cuBLAS sum','FullCells':'Custom GPU sum','cpu1':'Bismuth 1 and GPU 5','cpu2':'Bismuth 2 and GPU 4','device':'GPU 6','open1':'OpenBLAS 1 and GPU 5','intel1':'oneMKL 1 and GPU 5','compact':'GPU 3','HybridWide':'Bismuth 1 and GPU 2'}[key]
def export():
    sets=[('exact24','Reconstructed, one CPU table', 'Base Exact mkl ob'),('800','Generated, one CPU table','Current mkl ob mkl3 ob3'),('1300','Generated, one CPU table','Current mkl ob mkl3 ob3'),('issued','Six explicit CPU tables','HybridBase HybridExact intelstd openstd'),('fullgpu','Six explicit GPU tables','FullOriginal FullCells'),('gpu-final','Six GPU results, three computed','Original Cells'),('split','Six explicit tables, shared test','device cpu1 cpu2 intel1 open1'),('joint','Six results, three computed, shared test','compact HybridWide')]
    with (home/'Measurements.csv').open('w',newline='') as target:
        writer=csv.writer(target)
        writer.writerow(['Evidence set','Inputs','Matrix side','Implementation','Median first call (ms)','Median repeated (ms)','Round 1 (ms)','Round 2 (ms)','Round 3 (ms)','Median first + next three, total (ms)','Median peak host process (MiB)'])
        for name,label,methods in sets:
            for k in methods.split():
                d=group(name)[k]; vv=rounds(name,k)
                assert len(vv)==3 and math.isclose(median(vv),d['ms'])
                mem=d.get('rss')
                if mem is None:
                    prefix='24-' if name=='exact24' else ''
                    mem=median([int((f/name/(prefix+k+'-'+str(i)+'.kib')).read_text())/1024 for i in [1,2,3]])
                writer.writerow([name,label,1300 if name=='1300' else 800,field(name,k),f"{d.get('first',d.get('cold')):.3f}",f"{d['ms']:.3f}",*[f"{v:.3f}" for v in vv],f"{d['batch4']:.2f}" if 'batch4' in d else '',f"{mem:.1f}"])
if __name__=='__main__':
    export()
    print('ms saved, percent vs Intel, OpenBLAS, vs GPU, against prior CPU',ms('exact24','mkl')-ms('exact24','Exact'),change('exact24','Exact','mkl'),change('exact24','Exact','ob'),change('split','cpu1','device'),change('exact24','Exact','Base'))
    print('overall hypothetical if 10% of time',-0.1*change('exact24','Exact','mkl'),'at 1300',0.1*change('1300','Current','mkl'))
