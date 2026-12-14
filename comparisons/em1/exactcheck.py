"""Cross-check the digit oracle against scalar rational arithmetic, positive and negative."""
from exact import product,trace,Fraction,np
rng=np.random.default_rng(86491231)
def draw():
    z=rng.uniform(-1,1,(4,4,2))*np.exp2(rng.integers(-70,6,(4,4,2)))
    z[rng.random(z.shape)<.1]=0
    return z
def cmul(x,y):
    a,b=x
    c,d=y
    return a*c-b*d,a*d+b*c
def scalar(a,b):
    a,b=map(np.vectorize(Fraction,otypes=[object]),(a,b))
    return np.array([[list(map(sum,zip(*(cmul(x,y) for x,y in zip(row,col))))) for col in b.transpose(1,0,2)] for row in a],object)
for i in range(32):
    a,b,c,d=[draw() for _ in range(4)]
    if i%2:a*=np.eye(4)[:,:,None]
    pa=product(a[np.arange(4),np.arange(4)],b,True) if i%2 else product(a,b)
    exact=trace(pa,product(c,d))
    want=scalar(scalar(a,b),scalar(c,d))
    assert exact==tuple(-sum(want[j,j,k] for j in range(4)) for k in (0,1))
print('32 rational complex matrix traces passed')
