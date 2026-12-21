import sys, numpy as np
for f in sys.argv[1:]:
    H=np.fromfile(f,complex); m=int((np.sqrt(1+4*H.size)-1)/2); H=H.reshape(m+1,m)
    out=[]
    for k in range(10,m+1,10):
        e=np.zeros(k+1,complex); e[0]=1; A=np.eye(k+1,k)-H[:k+1,:k]
        y,*_=np.linalg.lstsq(A,e,rcond=None); out.append((k,-np.log(np.linalg.norm(e-A@y))))
    ev=np.linalg.eigvals(H[:m,:m]); ev=ev[np.argsort(-ev.real)]
    print(f.split('/')[-1],' '.join('%d:%.2f'%o for o in out),'| top Ritz',np.round(ev[:6],3),'| max |K| %.3f'%abs(ev).max(),'min re %.3f max im %.3f'%(ev.real.min(),ev.imag.max()))
