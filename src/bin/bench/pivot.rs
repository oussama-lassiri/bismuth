//! Two pivot strategies with the same P A Q = L U residual check, on unstructured dense inputs.
use super::{*,lapack::*};
type C2 = unsafe extern "C" fn(&i32,*mut f64,&i32,*mut i32,*mut i32,&mut i32);

pub(super) fn run(th: &str, n: usize) {
    if n > 2048 { return }
    let (a,d,mut info) = (rand(n*n,921),n as i32,-1);
    let (mut r,mut c,mut p,mut q) = (vec![0;n],vec![0;n],vec![0;n],vec![0;n]);
    // SAFETY: LP64 Fortran dgetc2 from the translated LAPACK reference.
    let f = unsafe { Lib::lapack().sym::<C2>("dgetc2_") };
    let (o,ot) = timed(&a, |x| {
        // SAFETY: square n by n array and two distinct n-entry pivot buffers.
        unsafe { f(&d,x.as_mut_ptr(),&d,r.as_mut_ptr(),c.as_mut_ptr(),&mut info) }
        assert_eq!(info,0);
    });
    let (b,bt) = timed(&a, |x| bismuth::getrf_full_piv(n,x,n,&mut p,&mut q).unwrap());
    let piv = |v: Vec<i32>| v.into_iter().map(|i| (i-1) as usize).collect::<Vec<_>>();
    report("rook vs getc2",n,"f64",th,ot,bt,
        [lu_err(n,&a,o,&piv(r),&piv(c)),lu_err(n,&a,b,&p,&q)],50.*n as f64*f64::EPSILON);
}
