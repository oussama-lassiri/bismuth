"""Cross-check every output digit of the trace kernel, before final rounding."""
import random, struct, subprocess, sys
from pathlib import Path
src=Path(sys.argv[1]).read_text()
a=src.index('/// A tile')
b=src.index('#[test]',a)
out=Path(sys.argv[2])
out.mkdir(exist_ok=True)
main=r'''
fn main() {
    use std::io::{stdin,stdout,Read,Write};
    assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"));
    let mut buf=Vec::new();
    stdin().read_to_end(&mut buf).unwrap();
    let mut words=buf.chunks_exact(8).map(|p|u64::from_le_bytes(p.try_into().unwrap()));
    let mut results=stdout().lock();
    while let Some(n)=words.next() {
        let e=words.next().unwrap() as i32;
        let wide=words.next().unwrap()==1;
        let mut block=|| (0..n).map(|_| [f64::from_bits(words.next().unwrap()),f64::from_bits(words.next().unwrap())]).collect::<Vec<_>>();
        let (a,b)=(block(),block());
        for im in [false,true] {
            // SAFETY: Python generator supplies equal even bounded slices and exact exponents.
            let z=unsafe { if wide {bismuth_ukr_f64_4x1_trace::<true>(&a,&b,e,im)}
                           else {bismuth_ukr_f64_4x1_trace::<false>(&a,&b,e,im)} };
            for v in z.d {results.write_all(&v.to_le_bytes()).unwrap()}
        }
    }
}'''
(out/'proof.rs').write_text(src[a:b]+main)
exe=out/'bench_openblas'
subprocess.run(['rustc','--edition=2021','-O','-C','overflow-checks=yes',out/'proof.rs','-o',exe],check=True)
def term(e,m,negative):
    assert -1022<=e<=1023 and 0<=m<2**52
    return (negative<<63)|((e+1023)<<52)|m
def asint(v,emin):
    if not v:return 0
    return (-1 if v>>63 else 1)*((1<<52)+(v%2**52))<<(((v>>52)&2047)-1023-emin)
def run(rows):
    data=bytearray()
    outputs=[]
    for a,b,lo1,hi1,lo2,hi2,wide in rows:
        n=len(a)//2
        e=hi1+hi2+4
        assert n<=768 and n%2==0 and len(b)==2*n and -800<=e<=900
        assert lo1+lo2>=e-(104 if wide else 52)
        data+=struct.pack('<QqQ',n,e,wide)
        data+=struct.pack('<%dQ'%(4*n),*a,*b)
        x=[asint(v,lo1) for v in a]; y=[asint(v,lo2) for v in b]
        re=sum(x[i]*y[i]-x[i+1]*y[i+1] for i in range(0,2*n,2))
        im=sum(x[i]*y[i+1]+x[i+1]*y[i] for i in range(0,2*n,2))
        outputs.extend([v<<(104+lo1+lo2-e) for v in (re,im)])
    result=subprocess.check_output([exe],input=data)
    assert len(result)==32*len(outputs)
    for k,(digits,exact) in enumerate(zip(struct.iter_unpack('<4q',result),outputs)):
        got=sum(v<<(52*(3-i)) for i,v in enumerate(digits))
        assert got==exact,(k,digits,got-exact)
    return len(outputs)
rng=random.Random(631759)
total=0
for batch in range(32):
    rows=[]
    for i in range(128):
        span=rng.choice([0,1,47,48,49,51,52,53,99,100,rng.randrange(101)])
        e=rng.choice([-800,900,0,rng.randrange(-800,901)])
        h1=rng.randrange(max(-922,e-4-1023),min(1023,e-4+922)+1)
        h2=e-4-h1
        left=rng.randrange(span+1)
        l1,l2=h1-left,h2-(span-left)
        n=rng.choice([2,4,6,8,16,30,66,128,256,766,768])
        def operand(lo,hi):
            if i%16==0:return [term(hi,(1<<52)-1,bool(batch%2))]*(2*n)
            if i%16==1:return [term(lo,1,False),term(hi,1,False)]*n
            return [term(rng.randint(lo,hi),rng.getrandbits(52),rng.getrandbits(1)) if rng.random()>.06 else 0 for _ in range(2*n)]
        a,b=operand(l1,h1),operand(l2,h2)
        if i%16==2: a[1::2]=a[::2]; b[1::2]=b[::2]
        rows.append((a,b,l1,h1,l2,h2,span>48 or bool(i%2)))
    total+=run(rows)
print(total,'real or imaginary exact integer comparisons passed')
