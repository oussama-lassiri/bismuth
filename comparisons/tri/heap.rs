#[allow(dead_code)]
mod allocation {
    include!("../syrk/heap.rs");

    pub fn measure(f: impl FnOnce()) -> (usize,usize) {
        let start = USED.load(Relaxed);
        PEAK.store(start, Relaxed);
        f();
        (PEAK.load(Relaxed) - start, USED.load(Relaxed) - start)
    }
}

fn main() {
    use bismuth::{Diag::Unit, Layout::ColMajor, Side::*, Transpose::*, Uplo::Lower};
    let args: Vec<_> = std::env::args().collect();
    let d: usize = args[1].parse().unwrap();
    let right = args[2]=="R";
    let tr = args[3]=="T";
    let pad: usize = args[4].parse().unwrap();
    let (m,n) = if right {(1,d)} else {(d,1)};
    let ld = m+pad;
    macro_rules! probe {
        ($ty:ty,$f:ident) => {{
            let mut a = vec![<$ty>::NAN; d*d];
            for j in 0..d { a[j*d+j+1..(j+1)*d].fill(0.); }
            let mut b = vec![1. as $ty; (n-1)*ld+m];
            let (peak, retained) = allocation::measure(|| {
                bismuth::$f(ColMajor,if right {Right} else {Left},Lower,
                    if tr {Trans} else {NoTrans},Unit,m,n,1.,&a,d,&mut b,ld);
            });
            assert!(b.iter().all(|&x| x == 1.));
            println!("{d},{right},{tr},{pad},{},{peak},{retained}", stringify!($ty));
        }};
    }
    if args[5]=="64" { probe!(f64,trsm_f64) } else { probe!(f32,trsm_f32) }
}
