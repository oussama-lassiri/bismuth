"""Check both complete matched comparison logs. No timing verdict."""
import argparse, csv, io, math
from pathlib import Path

def parse(text):
    solved, data, full = {}, {}, {}
    for line in text.splitlines():
        p=line.split()
        if line.startswith("PROJECTION "):
            row=dict(kv.split('=') for kv in p[1:])
            key=tuple(int(row[k]) for k in ('t','rhs','spin','mode'))
            if key in data: raise ValueError('duplicate projection')
            both=[complex(float(row[k+'_re']),float(row[k+'_im'])) for k in ('dfl','bis')]
            if not all(math.isfinite(abs(z)) for z in both): raise ValueError('nonfinite projection')
            data[key]=both
        elif line.startswith(('RESULT bismuth ', 'RESULT openQCD ', 'RESULT vector ')):
            row=dict(kv.split('=') for kv in p[2:])
            r=int(row['rhs'])
            if p[1]=='vector':
                norm,gap,ratio=map(float,(row['dfl_norm'],row['gap'],row['relative']))
                if r in full or not all(math.isfinite(x) for x in (norm,gap,ratio)) or norm<=0 or gap<0 or not math.isclose(ratio,gap/norm,rel_tol=1e-13):
                    raise ValueError('invalid solution distance')
                full[r]=ratio
            else:
                k=p[1],r
                rr=float(row['true_rel_res'])
                if k in solved or not 0<=rr<=1e-10:raise ValueError('invalid or duplicate residual')
                solved[k]=rr
    if set(solved)!={(tag,r) for tag in ('bismuth','openQCD') for r in range(4)} or set(full)!=set(range(4)):
        raise ValueError('incomplete solutions')
    if set(data)!={(t,r,s,k) for t in (16,24) for r in range(4) for s in range(4) for k in range(4)}:
        raise ValueError('incomplete projections')
    return solved,full,data

def export(logs):
    buf=io.StringIO()
    w=csv.writer(buf,lineterminator='\n')
    w.writerow(['run','t','rhs','spin','mode','dfl_abs','bis_abs','abs_diff','relative_to_dfl'])
    for i,log in enumerate(logs):
        solved,full,data=parse(log)
        for key,(a,b) in sorted(data.items()):
            error=abs(a-b)
            relative=error/abs(a) if a else (math.inf if b else 0.)
            w.writerow([i,*key,abs(a),abs(b),error,relative])
    return buf.getvalue()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs',nargs=2,type=Path)
    args=parser.parse_args()
    print(export([p.read_text() for p in args.logs]),end='')
