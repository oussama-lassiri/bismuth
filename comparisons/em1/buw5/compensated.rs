//! Independent, opt-in compensated contraction for finite, normal-scale inputs.
//! Never replaces the exact trace of rounded projections in meson_correlators.
use bismuth::complex::MesonOp;
type Z = [f64; 2];
const B: usize = 16;
#[derive(Clone, Copy, Default)]
struct Sum { hi: f64, lo: f64 }
type C = [Sum; 2];
impl Sum {
    #[inline(always)]
    fn add(&mut self, x: f64) {
        let s = self.hi + x;
        let v = s - self.hi;
        self.lo += (self.hi - (s - v)) + (x - v);
        self.hi = s;
    }
    #[inline(always)]
    fn product(&mut self, a: f64, b: f64) {
        let p = a*b;
        self.add(p);
        self.lo += a.mul_add(b, -p);
    }
    #[inline(always)]
    fn update(&mut self, a: Sum, b: Sum, sign: f64) {
        self.product(sign*a.hi, b.hi);
        self.lo += sign * (a.hi*b.lo + a.lo*b.hi + a.lo*b.lo);
    }
}
#[path = "strips.rs"]
mod strips;
use strips::{Packed,project};
#[path = "quarters.rs"]
mod quarters;

pub fn table(n: usize, sink: &[MesonOp], source: &[MesonOp], f: &[Z], rev: &[Z], out: &mut [Z]) {
    assert!(n>0 && n%2==0 && n.checked_mul(n)==Some(f.len()) && rev.len()==f.len());
    assert_eq!(Some(out.len()), sink.len().checked_mul(source.len()));
    if out.is_empty() { return }
    let sink = &quarters::pack(n,sink);
    let source = &quarters::pack(n,source);
    let h = n/2;
    let tiles = h.div_ceil(B);
    let workers = std::thread::available_parallelism().map_or(1,usize::from).min(tiles*tiles);
    let mut total = vec![C::default(); out.len()];
    let pairs = out.len();
    std::thread::scope(|scope| {
        let jobs: Vec<_> = (0..workers).map(|id| scope.spawn(move || {
            let mut u = vec![[C::default(); B*B]; 4*sink.len()];
            let mut v = vec![[C::default(); B*B]; 4*source.len()];
            let mut sums = vec![C::default(); pairs];
            for t in (id..tiles*tiles).step_by(workers) {
                let (r,c) = ((t%tiles)*B,(t/tiles)*B);
                quarters::fill(n,sink,f,r,c,false,&mut u);
                quarters::fill(n,source,rev,r,c,true,&mut v);
                for (left,right) in u.chunks(sink.len()).zip(v.chunks(source.len())) {
                    for (row,w) in sums.chunks_mut(sink.len()).zip(right) {
                        for (z,buf) in row.iter_mut().zip(left) {
                            let mut partial = [C::default(); 8];
                            for k in (0..B*B).step_by(8) {
                                for (i,p) in partial.iter_mut().enumerate() {
                                    let ([a,b],[x,y]) = (buf[k+i],w[k+i]);
                                    p[0].update(a,x,-1.); p[0].update(b,y,1.);
                                    p[1].update(a,y,-1.); p[1].update(b,x,-1.);
                                }
                            }
                            for part in partial {
                                for (a,b) in z.iter_mut().zip(part) { a.add(b.hi); a.add(b.lo); }
                            }
                        }
                    }
                }
            }
            sums
        })).collect();
        for job in jobs {
            for (dst, vals) in total.iter_mut().zip(job.join().unwrap()) {
                for (a,b) in dst.iter_mut().zip(vals) { a.add(b.hi); a.add(b.lo); }
            }
        }
    });
    for (z,t) in out.iter_mut().zip(total) {
        *z = t.map(|a| a.hi+a.lo);
        assert!(z.iter().all(|v| v.is_finite()));
    }
}
