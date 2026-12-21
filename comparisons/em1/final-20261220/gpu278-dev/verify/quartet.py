import numpy as np, sys
from scipy.optimize import minimize
rng=np.random.default_rng(0)
def load(p):
    H=np.fromfile(p,complex); m=int((np.sqrt(1+4*H.size)-1)/2); return H.reshape(m+1,m)
cols=["0","407","731","-1"]
D={"charm":[load(f"H/charm.{c}.bin") for c in cols],"light":[load(f"H/light.{c}.bin") for c in cols],"em1":[load(f"../engine/H/em1-t30.{c}.bin") for c in cols]}
def cheb(n,x): return np.cos(n*np.arccos(x+0j))
def rate_poly(f,lam,deg): return np.abs(f(lam)).max()**(1/deg)
th=np.linspace(0,2*np.pi,20001)
def table(lo,hi,b):
    lam=(lo+hi)/2+(hi-lo)/2*np.cos(th)+1j*b*np.sin(th); M=1-lam
    duet=lambda a: rate_poly(lambda l:l*(a*l+1-a),lam,2)
    A=np.arange(1,4,.005); best=min((duet(a),a) for a in A)
    d=1-(lo+hi)/2; f=np.sqrt(((hi-lo)/2)**2-b*b+0j)
    ch=lambda n: np.abs(cheb(n,(d-M)/f)/cheb(n,d/f)).max()**(1/n)
    return duet,best,ch(4),ch(24)
print("== the message's synthetic ellipses, recomputed")
for nm,e,a in [("Charm",(-.30,.72,.25),1.9),("Light",(-.33,.945,.35),2.625),("Em1",(-.52,.92,.45),2.625),("Phys",(-.55,.985,.45),2.625)]:
    duet,best,q,inf=table(*e); print(nm,"reported a %.4f best %.4f (a=%.2f) cheb4 %.4f cheb24 %.4f  K for 23.03 e-folds: duet %.0f quartet %.0f"%(duet(a),*best,q,inf,-23.026/np.log(best[0]),-23.026/np.log(q)))
def ap(H,v):
    n=np.flatnonzero(v)[-1]+1; w=np.zeros_like(v); w[:n+1]=H[:n+1,:n]@v[:n]; return w
def run(H,quads,K):
    r=np.zeros(H.shape[0],complex); r[0]=1; out=[0.]; i=0
    while 2*(i+1)<=min(K,H.shape[1]):
        s,p=quads[i%len(quads)]; w=ap(H,r); r=(1-s+p)*r+ap(H,(s-2*p)*r+p*w); i+=1
        n=np.linalg.norm(r)
        if not np.isfinite(n) or n>1e6: return np.array(out+[-99.])
        out.append(-np.log(n))
    return np.array(out)
def gm(H):
    out=[]; m=H.shape[1]
    for k in range(2,m+1,2):
        e=np.zeros(k+1,complex); e[0]=1; A=np.eye(k+1,k)-H[:k+1,:k]; y,*_=np.linalg.lstsq(A,e,rcond=None); out.append(-np.log(np.linalg.norm(e-A@y)))
    return np.array([0.]+out)
def need(h,t):
    i=np.flatnonzero(h>=t); return 2*i[0] if len(i) else None
dq=lambda a:[(1+a,a)]
KM={"charm":60,"light":340,"em1":140}; goal=23.026
def score(case,quads): return min(run(H,quads,KM[case])[-1] for H in D[case][:3])
def ellipse_quads(d,f2):
    f=np.sqrt(f2+0j); r=[d-f*np.cos(np.pi*(2*k+1)/8) for k in range(4)]
    out=[]
    for i,j in ((0,3),(1,2)):
        out.append((( 1/r[i]+1/r[j]).real,(1/(r[i]*r[j])).real))
    return out
def fit_ellipse(ev):
    # smallest asymptotic factor over ellipses (d,c,b) that contain the points
    M=1-ev; pts=np.concatenate([M,M.conj()])
    def rho(p):
        d,f2=p
        if d<=0: return 9
        f=np.sqrt(f2+0j); g=lambda z: np.abs(z+np.sqrt(z-1)*np.sqrt(z+1)); h=lambda z: np.maximum(g(z),1/g(z))
        return (h((d-pts)/f)).max()/h(np.array([d/f]))[0]
    best=min((minimize(rho,(d,f2),method="Nelder-Mead",options=dict(xatol=1e-5,fatol=1e-7,maxiter=4000)) for d in (.5,.65,.8) for f2 in (-.1,.02,.1,.25)),key=lambda r:r.fun)
    return best.x,best.fun
for case in D:
    print("\n==",case,"measured operator, LapH columns, e-folds after",KM[case],"K (worst of three columns)")
    G=[gm(H) for H in D[case][:3]]
    print("GMRES bound  %.2f"%min(g[-1] for g in G),"K to 1e-10:",[need(g,goal) for g in G])
    best=max((score(case,dq(a)),a) for a in np.arange(1.2,3.3,.025))
    fz={"charm":1.9,"light":2.625,"em1":2.3}[case]
    print("Duet a=%.3f (ours) %.2f  K to 1e-10:"%(fz,score(case,dq(fz))),[need(run(H,dq(fz),KM[case]),goal) for H in D[case][:3]],"| best a=%.3f %.2f"%(best[1],best[0]))
    bq=None
    ev=np.concatenate([np.linalg.eigvals(H[:H.shape[1],:]) for H in D[case][:3]])
    (d,f2),rho=fit_ellipse(ev); q=ellipse_quads(d,f2)
    print("Quartet from the ellipse around ALL Ritz values: d=%.3f f2=%.4f predicted factor %.4f (%.4f e-folds/K); delivers %.2f"%(d,f2,rho,-np.log(rho),score(case,q)),"K:",[need(run(H,q,KM[case]),goal) for H in D[case][:3]])
    starts=[sum(q,()),(1+fz,fz)*2]+[tuple(np.array(sum(q,()))*(1+.25*rng.normal(size=4))) for _ in range(10)]+[tuple(np.array((1+fz,fz)*2)*(1+.15*rng.normal(size=4))) for _ in range(10)]
    res=min((minimize(lambda p:-score(case,[(p[0],p[1]),(p[2],p[3])]),s,method="Nelder-Mead",options=dict(maxiter=220,xatol=1e-4,fatol=1e-3)) for s in starts),key=lambda r:r.fun)
    p=res.x; bq=[(p[0],p[1]),(p[2],p[3])]
    print("Best possible Quartet (4 numbers tuned on these very columns) %.2f"%-res.fun,np.round(p,3),"K:",[need(run(H,bq,KM[case]),goal) for H in D[case][:3]],"gain over best Duet %.1f%%"%(100*(1-best[0]/-res.fun)))
    for k in (12,16,32):
        for i,c in ((3,"noise"),(0,"LapH 0")):
            ev=np.linalg.eigvals(D[case][i][:k,:k]); (d,f2),rho=fit_ellipse(ev); q=ellipse_quads(d,f2)
            print("  auto-fit, %d Arnoldi steps on %s: predicts %.3f e-folds/K, delivers %.2f in total"%(k,c,-np.log(rho),score(case,q)))
