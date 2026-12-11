//! Complex factor and inverse checks use the linked OpenBLAS complex product for both reconstructions.
use super::{*,lapack::*};
type C = [f64;2];
type RfZ = unsafe extern "C" fn(&i32,&i32,*mut C,&i32,*mut i32,&mut i32) -> i32;
type RiZ = unsafe extern "C" fn(&i32,*mut C,&i32,*const i32,*mut C,&i32,&mut i32);
type Zg = unsafe extern "C" fn(i32,i32,i32,i32,i32,i32,*const C,*const C,i32,*const C,i32,*const C,*mut C,i32);
const ZERO: C = [0.,0.];
const ONE: C = [1.,0.];

fn norm(a: &[C], n: usize) -> f64 {
    let mut sums = vec![0.;n];
    for col in a.chunks_exact(n) {
        for (sum,&[x,y]) in sums.iter_mut().zip(col) {
            assert!(x.is_finite() && y.is_finite());
            *sum += x.hypot(y)
        }
    }
    let v = sums.into_iter().fold(0.,f64::max);
    assert!(v.is_finite()); v
}
fn error(n: usize, a: &[C], b: &[C], mut rhs: Vec<C>, factor: bool) -> f64 {
    wait_idle();
    let d = n as i32;
    assert!([a.len(),b.len(),rhs.len()].iter().all(|&l| l==n*n));
    let den = if factor { norm(&rhs,n) } else { norm(a,n)*norm(b,n) };
    assert!(den.is_finite() && den>0.);
    // SAFETY: exact LP64 complex-double GEMM with three n*n matrices, distinct output and live scalars.
    unsafe { Lib::blas().sym::<Zg>("cblas_zgemm")(102,111,111,d,d,d,&ONE,a.as_ptr(),d,b.as_ptr(),d,
        &[-1.,0.],rhs.as_mut_ptr(),d); }
    norm(&rhs,n)/den
}
pub(super) fn run(th: &str, n: usize) {
    // SAFETY: LP64 complex double routines from the C_LAPACK OpenBLAS build.
    let (rf,ri) = unsafe { (Lib::lapack().sym::<RfZ>("zgetrf_"),Lib::lapack().sym::<RiZ>("zgetri_")) };
    let (d,mut info,mut op,mut bp) = (n as i32,-1,vec![0;n],vec![0;n]);
    let a: Vec<C> = rand(n*n,37).into_iter().zip(rand(n*n,587)).map(|(x,y)| [x,y]).collect();
    let (o,ot) = timed(&a, |x| {
        // SAFETY: square matrix with n initialized columns and n pivots.
        unsafe { rf(&d,&d,x.as_mut_ptr(),&d,op.as_mut_ptr(),&mut info); }
        assert_eq!(info,0);
    });
    let (b,bt) = timed(&a, |x| bismuth::zgetrf(n,n,x,n,&mut bp).unwrap());
    let piv = op.iter().map(|&j| (j-1) as usize).collect::<Vec<_>>();
    let lu_err = |mut u: Vec<C>, ip: &[usize]| {
        let (mut l,mut pa) = (vec![ZERO;n*n],a.clone());
        for (j,&p) in ip.iter().enumerate() {
            assert!((j..n).contains(&p));
            for col in pa.chunks_mut(n) { col.swap(j,p) }
            l[j+j*n]=ONE;
            for i in j+1..n { l[i+j*n]=u[i+j*n]; u[i+j*n]=ZERO; }
        }
        error(n,&l,&u,pa,true)
    };
    report("zgetrf",n,"c64",th,ot,bt,[lu_err(o.clone(),&piv),lu_err(b,&bp)],50.*n as f64*f64::EPSILON);
    let mut work = vec![ZERO;n*128];
    let (x,ot) = timed(&o, |x| {
        // SAFETY: same n*n factors and pivots from zgetrf, 128n complex workspace entries.
        unsafe { ri(&d,x.as_mut_ptr(),&d,op.as_ptr(),work.as_mut_ptr(),&(work.len() as i32),&mut info) }
        assert_eq!(info,0)
    });
    let (y,bt) = timed(&o,|x| bismuth::zgetri(n,x,n,&piv).unwrap());
    let mut eye = vec![ZERO;n*n];
    for i in 0..n { eye[i+i*n]=ONE; }
    report("zgetri",n,"c64",th,ot,bt,[error(n,&a,&x,eye.clone(),false),error(n,&a,&y,eye,false)],1e-12*(n as f64).sqrt());
}
