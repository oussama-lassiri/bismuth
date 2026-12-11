use super::{*,lapack::*};

// The OpenBLAS interface returns int for potrf, the translated LAPACK potri returns void.
type Pot<R> = unsafe extern "C" fn(*const u8,&i32,*mut f64,&i32,&mut i32) -> R;
pub(super) fn run(th: &str, n: usize) {
    // SAFETY: double precision LP64 dpotrf and dpotri on the separate OpenBLAS LAPACK reference.
    let (rf,ri) = unsafe { (Lib::lapack().sym::<Pot<i32>>("dpotrf_"),Lib::lapack().sym::<Pot<()>>("dpotri_")) };
    let mut a = rand(n*n,12391);
    for j in 0..n {
        a[j+j*n]=1.;
        for i in j+1..n { a[i+j*n] /= n as f64; a[j+i*n]=a[i+j*n]; }
    }
    let pot = |factor: bool, m: &mut [f64]| {
        let (d,mut info) = (n as i32,-1);
        // SAFETY: L, ld=n, n*n matrix matching the named double precision routine.
        unsafe {
            if factor { rf(b"L".as_ptr(),&d,m.as_mut_ptr(),&d,&mut info); }
            else { ri(b"L".as_ptr(),&d,m.as_mut_ptr(),&d,&mut info) }
        }
        assert_eq!(info,0);
    };
    let (l,ot) = timed(&a, |x| pot(true,x));
    let (b,bt) = timed(&a, |x| bismuth::potrf_f64(bismuth::Uplo::Lower,n,x,n).unwrap());
    let recon = |mut x: Vec<f64>| {
        let mut t = vec![0.;n*n];
        for j in 0..n {
            x[j*n..j*n+j].fill(0.);
            for i in j..n { t[j+i*n]=x[i+j*n] }
        }
        residual(n,&x,&t,a.clone(),true)
    };
    report("potrf",n,"f64",th,ot,bt,[recon(l.clone()),recon(b)],50.*n as f64*f64::EPSILON);
    let (o,ot) = timed(&l, |x| pot(false,x));
    let (b,bt) = timed(&l, |x| bismuth::potri_f64(bismuth::Uplo::Lower,n,x,n).unwrap());
    let err = |mut x: Vec<f64>| {
        let mut eye = vec![0.;n*n];
        for j in 0..n {
            eye[j+j*n]=1.;
            for i in j+1..n { x[j+i*n]=x[i+j*n] }
        }
        residual(n,&a,&x,eye,false)
    };
    report("potri",n,"f64",th,ot,bt,[err(o),err(b)],1e-12*(n as f64).sqrt());
}
