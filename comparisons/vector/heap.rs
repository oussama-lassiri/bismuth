// Reuse the SYRK probe's counting allocator in a separate, untimed binary.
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
    use bismuth::{Layout::ColMajor, Transpose::*};
    let args: Vec<_> = std::env::args().collect();
    let n: usize = args[1].parse().unwrap();
    let k: usize = args[2].parse().unwrap();
    let ld: usize = args[3].parse().unwrap();
    macro_rules! probe {
        ($ty:ty,$f:ident) => {{
            let a = vec![1. as $ty; k];
            let b = vec![1. as $ty; n*k];
            let mut c = vec![0. as $ty; (n-1)*ld+1];
            let (peak, retained) = allocation::measure(|| {
                bismuth::$f(ColMajor,NoTrans,Trans,1,n,k,1.,&a,1,&b,n,0.,&mut c,ld);
            });
            assert!(c.iter().step_by(ld).all(|&x| x == k as $ty));
            println!("{n},{k},{ld},{},{peak},{retained}", stringify!($ty));
        }};
    }
    if args[4]=="64" { probe!(f64,gemm_f64) } else { probe!(f32,gemm_f32) }
}
