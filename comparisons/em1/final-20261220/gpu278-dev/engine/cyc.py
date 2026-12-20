import numpy as np, itertools
from poly import *
D={f:[load(f,c) for c in COLS] for f in ("em1-t30","em1-t36")}
def run(f,seq,cycles=2):
    R=[start(H) for H in D[f]]; g=[]
    for _ in range(cycles):
        S=[]
        for H,r in zip(D[f],R):
            s=r
            for a in seq: s=K(H, a*K(H,s)+(1-a)*s)
            S.append(s)
        g.append(min(gain(r,s) for r,s in zip(R,S))); R=S
    return g
for a in (2.0,2.1,2.2,2.3,2.4,2.5): print('one',a,['%.3f'%x for f in D for x in run(f,[a]*20)])
best=[]
for a in np.arange(1.2,2.3,.2):
    for b in np.arange(2.2,4.1,.2):
        g=run('em1-t30',[a,b]*10); best.append((min(g),a,b,g))
best.sort(reverse=True)
for x in best[:5]: print('two',x[1:3],['%.3f'%v for v in x[3]],['%.3f'%v for v in run('em1-t36',[x[1],x[2]]*10)])
best=[]
for a,b,c in itertools.product(np.arange(1.0,2.3,.3),np.arange(1.8,3.1,.3),np.arange(2.4,4.6,.4)):
    g=run('em1-t30',([a,b,c]*7)[:20]); best.append((min(g),a,b,c,g))
best.sort(reverse=True)
for x in best[:5]: print('three',x[1:4],['%.3f'%v for v in x[4]])
