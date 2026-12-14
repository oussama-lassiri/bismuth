//! Pure f64 and verified mixed precision on identical inputs. GETRI alone starts from factors.
//! IR inversion starts from A and is also paired with the complete f64 factor + inversion.
use super::{*,lapack::*};
type Sv = unsafe extern "C" fn(&i32,&i32,*mut f64,&i32,*mut i32,*mut f64,&i32,&mut i32) -> i32;
type Ri = unsafe extern "C" fn(&i32,*mut f64,&i32,*const i32,*mut f64,&i32,&mut i32);

pub(super) fn solves(th: &str, n: usize) {
    compare(th, n, matrix(n), None)
}

// Opt-in comparisons only. Use both the main suite's permuted dominant
// system and a dense system with no dominant columns or rows.
pub(super) fn adaptive(th: &str, n: usize) {
    compare(th,n,matrix(n),Some("dominant"));
    compare(th,n,general(n),Some("general"));
}

fn general(n: usize) -> Vec<f64> {
    let mut a = rand(n*n, 8209);
    for v in &mut a { *v /= (n as f64).sqrt() }
    for i in 0..n { a[i*(n+1)] += 2.; }
    a
}

// Repeat the complete solve suite for each family, adding checked f64 inversion.
// Every inverse from A uses the same unverified DGETRF + DGETRI baseline.
pub(super) fn checked(th: &str, n: usize) {
    if n < 2048 { return }
    compare(th,n,matrix(n),Some("perm"));
    compare(th,n,general(n),Some("dense"));
}

fn compare(th: &str, n: usize, a: Vec<f64>, kind: Option<&str>) {
    let (d,mut info) = (n as i32,-1);
    let mut system = a.clone();
    system.extend(rand(n,93));
    let (mut op, mut bp) = (vec![0;n], vec![0;n]);
    let lib = Lib::lapack();
    // SAFETY: Fortran LP64 entry points, no character arguments.
    let (sv,rf,ri) = unsafe { (lib.sym::<Sv>("dgesv_"),lib.sym::<Rf>("dgetrf_"),lib.sym::<Ri>("dgetri_")) };
    let (x,ot) = timed(&system, |ab| {
        let (m,b) = ab.split_at_mut(n*n);
        // SAFETY: n*n input matrix, n pivot indices and a disjoint n-vector for one RHS.
        unsafe { sv(&d,&1,m.as_mut_ptr(),&d,op.as_mut_ptr(),b.as_mut_ptr(),&d,&mut info); }
        assert_eq!(info,0);
    });
    let (y,bt) = timed(&system, |ab| {
        let (m,b) = ab.split_at_mut(n*n);
        bismuth::gesv_f64(n,1,m,n,&mut bp,b,n).unwrap()
    });
    let solve_err = |x: &[f64]| residual(n,&a,x,system[n*n..].to_vec(),false);
    let (xe, tol) = (solve_err(&x[n*n..]), 1e-12*(n as f64).sqrt());
    let label = |s: &str| match kind { Some(k) => format!("{s}_{k}"), None => s.to_owned() };
    report(&label("gesv"),n,"f64",th,ot,bt,[xe,solve_err(&y[n*n..])],tol);
    drop((x,y));
    if matches!(kind, Some("dominant" | "general")) {
        let rhs = &system[n*n..];
        let (times,(out,res,high)) = measure(|| bismuth::solve_f64_ir(n,1,&a,rhs).unwrap());
        println!("{} {n}: internal {res:e}, fallback {high}", label("solve_ir"));
        let err = solve_err(&out);
        assert!(res.is_finite() && res <= tol/10. && err < tol/10.);
        report(&label("solve_ir"),n,"f64",th,ot,times,[xe,err],tol);
        let (times,(out,res,path)) = measure(|| bismuth::solve_f64_auto(n,1,&a,rhs).unwrap());
        let cap = if kind == Some("dominant") { 12 } else { 32 };
        assert!(matches!(path,bismuth::SolvePath::Jacobi { steps } if (1..=cap).contains(&steps)));
        println!("{} {n}: internal {res:e}, path {path:?}", label("solve_auto"));
        let err = solve_err(&out);
        assert!(res.is_finite() && res <= tol/10. && err < tol/10.);
        report(&label("solve_auto"),n,"f64",th,ot,times,[xe,err],tol);
        return
    }
    let (mut factors,mut work) = (a.clone(),vec![0.;n*128]);
    wait_idle();
    factor(n,&mut factors,&mut op,rf);
    let mut inv = |m: &mut [f64], piv: &[i32]| {
        // SAFETY: n*n LU with n pivots from dgetrf, length-128n workspace and valid leading dimension.
        unsafe { ri(&d,m.as_mut_ptr(),&d,piv.as_ptr(),work.as_mut_ptr(),&(work.len() as i32),&mut info) }
        assert_eq!(info,0)
    };
    let inv_err = |x: &[f64]| {
        let mut eye = vec![0.;n*n];
        for i in 0..n { eye[i*n+i]=1. }
        residual(n,&a,x,eye,false)
    };
    let (z,zt) = timed(&factors,|m| inv(m,&op));
    let piv: Vec<_> = op.iter().map(|&i| (i-1) as usize).collect();
    let (w,wt) = timed(&factors,|m| bismuth::getri_f64(n,m,n,&piv).unwrap());
    report(&label("getri"),n,"f64",th,zt,wt,[inv_err(&z),inv_err(&w)],tol);
    drop((z,w,factors));
    if n < 2048 { return }
    let check = || {
        let (stats,(out,internal)) = measure(|| bismuth::invert_f64_checked(n,&a).unwrap());
        let be = inv_err(&out);
        // Undo the independent OpenBLAS residual normalization with one ulp of margin.
        assert!((0.0..=tol/10.).contains(&internal) && be < tol/10.);
        assert!(be * (norm(&a,n)*norm(&out,n) + 1.) < 1. - f64::EPSILON);
        (stats,internal,be)
    };
    // Balance early and late checks across sizes and input families in the optional suite.
    let early = (kind.is_some() && ((kind == Some("dense")) ^ (n > 2048))).then(check);
    let (z,full) = timed(&a,|m| { factor(n,m,&mut op,rf); inv(m,&op) });
    let (w,pure) = timed(&a,|m| {
        bismuth::getrf_f64(n,n,m,n,&mut bp).unwrap();
        bismuth::getri_f64(n,m,n,&bp).unwrap()
    });
    let ze = inv_err(&z);
    report(&label("inverse"),n,"f64",th,full,pure,[ze,inv_err(&w)],tol);
    drop((z,w));
    for inverse in [false,true] {
        let solve = || if inverse { bismuth::invert_f64_ir(n,&a) }
            else { bismuth::solve_f64_ir(n,1,&a,&system[n*n..]) }.unwrap();
        let (stats,(out,internal,fallback)) = measure(solve);
        let (op,baseline,oe,be) = if inverse { ("inverse_ir",full,ze,inv_err(&out)) }
            else { ("solve_ir",ot,xe,solve_err(&out)) };
        let key = label(op);
        println!("{key} {n}: internal {internal:e}, fallback {fallback}");
        assert!(internal.is_finite() && internal <= tol/10.);
        assert!(be < tol/10., "independent IR residual {be}");
        report(&key,n,"f64",th,baseline,stats,[oe,be],tol);
    }
    if kind.is_some() {
        let (stats,internal,be) = early.unwrap_or_else(check);
        let key = label("inverse_checked");
        println!("{key} {n}: internal {internal:e}");
        report(&key,n,"f64",th,full,stats,[ze,be],tol);
    }
}

fn measure<T: PartialEq>(solve: impl Fn() -> T) -> (Stats, T) {
    wait_idle();
    let expected = solve(); // warmup
    let sample = || {
        let (c,t) = (cpu_secs(),Instant::now());
        let result = black_box(solve());
        let elapsed = t.elapsed().as_secs_f64();
        let stats = (elapsed,(cpu_secs()-c)/elapsed);
        verify_repeat(&result, &expected);
        (stats,result)
    };
    let mut times = [sample().0,sample().0,(0.,0.)];
    let (last,result) = sample();
    times[2] = last;
    times.sort_by(|x,y| x.0.total_cmp(&y.0));
    (times[1],result)
}
