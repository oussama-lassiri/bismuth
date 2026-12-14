//! Destructive operations use one warmup, then three consecutive calls with input reset outside each timer.
use super::*;
pub(super) type Stats = (f64, f64);

pub(super) fn timed<T: Copy + PartialEq>(input: &[T], mut call: impl FnMut(&mut [T])) -> (Vec<T>, Stats) {
    wait_idle();
    let mut out = input.to_vec();
    call(&mut out);
    let expected = out.clone();
    let mut sample = || {
        out.copy_from_slice(input);
        let (cpu, start) = (cpu_secs(), Instant::now());
        call(black_box(&mut out));
        black_box(&out);
        let seconds = start.elapsed().as_secs_f64();
        let stats = (seconds, (cpu_secs() - cpu) / seconds);
        // The independent residual test on the returned buffer must apply to
        // every timed result. Reject even an isolated discrepancy.
        verify_repeat(&out, &expected);
        stats
    };
    let mut samples = [sample(), sample(), sample()];
    samples.sort_by(|a,b| a.0.total_cmp(&b.0));
    (out, samples[1])
}

pub(super) fn report(cat: &str, n: usize, ty: &str, th: &str, ob: Stats, bi: Stats, errors: [f64;2], bound: f64) {
    assert!(errors.iter().all(|e| e.is_finite() && *e < bound), "{cat} n={n}: residuals {errors:?} >= {bound}");
    let count: f64 = th.split_whitespace().next().unwrap().parse().unwrap();
    let flag = if count > 1. && ob.1.min(bi.1) < 0.9*count { " ⚠ low utilization" } else { "" };
    println!("residual {cat} {n} {th}: OB {:.4e} BI {:.4e}", errors[0], errors[1]);
    println!("ROW\t{cat}\t{n}\t{ty}\t{th}\t{:.3}\t{:.3}\t{:.3}\t{:.3e}\t{:.1}\t{:.1}{flag}",
        ob.0*1e3, bi.0*1e3, ob.0/bi.0, errors[1], ob.1, bi.1);
}

pub(super) fn matrix(n: usize) -> Vec<f64> {
    let mut a = rand(n*n, 1717);
    for v in &mut a { *v /= n as f64 }
    for i in 0..n { a[(i+7)%n+i*n] += 1.0; } // strict diagonal dominance after row permutation
    a
}
pub(super) fn norm(x: &[f64], n: usize) -> f64 {
    let mut sums = vec![0.; n];
    for col in x.chunks_exact(n) {
        for (sum, &v) in sums.iter_mut().zip(col) { assert!(v.is_finite()); *sum += v.abs(); }
    }
    let m = sums.into_iter().fold(0., f64::max);
    assert!(m.is_finite()); m
}
/// Relative infinity-norm residual of a*b - rhs. Factor checks divide only by the input norm.
pub(super) fn residual(n: usize, a: &[f64], b: &[f64], mut rhs: Vec<f64>, factor: bool) -> f64 {
    wait_idle();
    assert_eq!(a.len(), n*n); assert_eq!(b.len(), rhs.len()); assert_eq!(b.len()%n, 0);
    let mut scale = norm(&rhs,n);
    if !factor { scale += norm(a,n)*norm(b,n) }
    assert!(scale.is_finite() && scale > 0.);
    let d = n as i32;
    // SAFETY: above lengths cover column-major A(n,n), B and RHS(n,nrhs), all ld=n and disjoint output.
    unsafe { bismuth::ffi_openblas::cblas_dgemm(102,111,111,d,(b.len()/n) as i32,d,1.,a.as_ptr(),d,
        b.as_ptr(),d,-1.,rhs.as_mut_ptr(),d) }
    norm(&rhs,n)/scale
}
pub(super) fn lu_err(n: usize, a: &[f64], mut lu: Vec<f64>, rows: &[usize], cols: &[usize]) -> f64 {
    let (mut l, mut pa) = (vec![0.; n*n], a.to_vec());
    assert_eq!(rows.len(), n);
    for (j,&p) in rows.iter().enumerate() {
        assert!((j..n).contains(&p));
        for col in pa.chunks_mut(n) { col.swap(j,p) }
        l[j+j*n] = 1.;
        for i in j+1..n { l[i+j*n] = lu[i+j*n]; lu[i+j*n] = 0.; }
    }
    for (j,&p) in cols.iter().enumerate() {
        assert!((j..n).contains(&p));
        for i in 0..n { pa.swap(i+j*n,i+p*n) }
    }
    residual(n,&l,&lu,pa,true)
}
pub(super) type Rf = unsafe extern "C" fn(&i32,&i32,*mut f64,&i32,*mut i32,&mut i32) -> i32;
pub(super) fn factor(n: usize, a: &mut [f64], piv: &mut [i32], rf: Rf) {
    assert_eq!((a.len(),piv.len()),(n*n,n));
    let (d,mut info) = (n as i32,-1);
    // SAFETY: LP64 dgetrf, square contiguous matrix with n pivots, live inputs and exclusive outputs.
    unsafe { rf(&d,&d,a.as_mut_ptr(),&d,piv.as_mut_ptr(),&mut info); }
    assert_eq!(info,0);
}
pub(super) fn lu(th: &str, n: usize) {
    // SAFETY: OpenBLAS LAPACK reference exports the LP64 Fortran dgetrf signature.
    let rf: Rf = unsafe { Lib::lapack().sym("dgetrf_") };
    let (a,mut op,mut bp) = (matrix(n), vec![0;n], vec![0;n]);
    let (o,ot) = timed(&a, |x| factor(n,x,&mut op,rf));
    let (b,bt) = timed(&a, |x| bismuth::getrf_f64(n,n,x,n,&mut bp).unwrap());
    let op: Vec<_> = op.iter().map(|&x| (x-1) as usize).collect();
    report("getrf",n,"f64",th,ot,bt,[lu_err(n,&a,o,&op,&[]),lu_err(n,&a,b,&bp,&[])],50.*n as f64*f64::EPSILON);
}

pub(super) fn verify_repeat<T: PartialEq>(actual: &T, expected: &T) {
    assert!(actual == expected, "output or solver path changed between samples");
}

#[test]
#[should_panic(expected = "between samples")]
fn catches_wrong_first_result() {
    for value in [2., 1., 1.] { verify_repeat(&vec![value], &vec![1.]); }
}

#[test]
#[should_panic(expected = "between samples")]
fn catches_method_changes_with_identical_values() {
    verify_repeat(&(vec![1.], 0., true), &(vec![1.], 0., false));
}
