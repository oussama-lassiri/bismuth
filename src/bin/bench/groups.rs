//! Batch and nested comparisons. Nested times include identical thread launch and synchronization.
use super::*;

pub(super) fn rows(cat: &str, th: &str) {
    if !th.starts_with("24 ") { return }
    // SAFETY: exact LP64 CBLAS GEMM signatures, library is loaded for process lifetime.
    let (dg, sg) = unsafe { (Lib::blas().sym::<Gemm<f64>>("cblas_dgemm"), Lib::blas().sym::<Gemm<f32>>("cblas_sgemm")) };
    if cat == "batch" {
        for (count, n) in [(4096, 16), (1024, 32), (256, 64)] {
            let (len, dims) = (count*n*n, format!("{count} x {n}^3"));
            let (a,b) = (rand(len, 181), rand(len, 291));
            let (af,bf) = (a.iter().map(|&x| x as f32).collect::<Vec<_>>(), b.iter().map(|&x| x as f32).collect::<Vec<_>>());
            let step = n*n;
            row(cat, &dims, "f64", th, len, 1e-12*(n as f64).sqrt(), true,
                |c| apply(n, &a, &b, c, dg, false),
                |c| bismuth::gemm_strided_batched_f64(ColMajor,NoTrans,NoTrans,n,n,n,1.,&a,n,step,&b,n,step,0.,c,n,step,count));
            row(cat, &dims, "f32", th, len, 1e-4*(n as f64).sqrt(), false,
                |c| apply(n, &af, &bf, c, sg, false),
                |c| bismuth::gemm_strided_batched_f32(ColMajor,NoTrans,NoTrans,n,n,n,1.,&af,n,step,&bf,n,step,0.,c,n,step,count));
        }
    } else {
        for (count, n) in [(8, 512), (16, 256)] {
            let (len, dims) = (count*n*n, format!("{count} x {n}^3"));
            let (a,b) = (rand(len, 153), rand(len, 719));
            row(cat, &dims, "f64", th, len, 1e-12*(n as f64).sqrt(), count==8,
                |c| apply(n, &a, &b, c, dg, true),
                |c| concurrent(n, &a, &b, c, |x,y,z| gemm_f64(ColMajor,NoTrans,NoTrans,n,n,n,1.,x,n,y,n,0.,z,n)));
        }
    }
}

fn apply<T: From<f32> + Send + Sync>(n: usize, a: &[T], b: &[T], c: &mut [T], ob: Gemm<T>, nested: bool) {
    let d = n as i32;
    let run = |x: &[T], y: &[T], z: &mut [T]| {
        // SAFETY: disjoint n*n matrices, column-major, leading dimensions n. No thread mutates BLAS settings.
        unsafe { ob(102,111,111,d,d,d,T::from(1.),x.as_ptr(),d,y.as_ptr(),d,T::from(0.),z.as_mut_ptr(),d) }
    };
    if nested { return concurrent(n,a,b,c,run) }
    for ((x,y),z) in a.chunks_exact(n*n).zip(b.chunks_exact(n*n)).zip(c.chunks_exact_mut(n*n)) { run(x,y,z) }
}

fn concurrent<T: Send + Sync>(n: usize, a: &[T], b: &[T], c: &mut [T], run: impl Fn(&[T], &[T], &mut [T]) + Sync) {
    // All callers wait for a single release. Dropping the sender also releases them if a spawn fails.
    let (release, gate) = std::sync::mpsc::channel::<()>();
    let gate = std::sync::Mutex::new(gate);
    let (run, gate) = (&run, &gate);
    std::thread::scope(|scope| {
        for ((x,y),z) in a.chunks_exact(n*n).zip(b.chunks_exact(n*n)).zip(c.chunks_exact_mut(n*n)) {
            scope.spawn(move || { let _ = gate.lock().unwrap().recv(); run(x,y,z); });
        }
        drop(release);
    });
}
