//! The C library as a program sees it: the same symbol of OpenBLAS and of the libbismuth.so in `BISMUTH_CABI_LIB`.
use super::*;
type P = *const f64;
type M = *mut f64;
type I = c_int;
/// Column-major matrices are parts of a matrix with this many rows. It is small for the small ones, because `row` copies all of it.
fn rows_around(n: usize) -> usize { if n > 100 { 2100 } else { 300 } }

/// Milliseconds with four digits or more, however short the call was.
fn ms(seconds: f64) -> String { format!("{:.*}", (3.0 - (seconds * 1e3).log10().floor()).max(4.0) as usize, seconds * 1e3) }

/// Times `call(library)(out)` for both. `out` is `input` before every call. Results may differ by `bound`, relative to the largest.
/// The library that goes first changes from row to row.
fn row<F: FnMut(&mut [f64])>(name: &str, shape: &str, th: &str, input: &[f64], bound: f64, call: impl Fn(&Lib) -> F) {
    let run = |lib: &Lib| {
        let (mut f, mut out) = (call(lib), input.to_vec());
        wait_idle();
        f(&mut out);
        // Short calls are repeated, and what the copy of the input takes is measured and subtracted.
        let start = Instant::now();
        out.copy_from_slice(input);
        f(&mut out);
        let count = (0.03 / start.elapsed().as_secs_f64()).clamp(1.0, 1e5) as u32;
        let mut samples = [(); 5].map(|()| {
            let (cpu, start) = (cpu_secs(), Instant::now());
            for _ in 0..count { out.copy_from_slice(input); f(black_box(&mut out)); }
            let (wall, cpu) = (start.elapsed().as_secs_f64(), cpu_secs() - cpu);
            let start = Instant::now();
            for _ in 0..count { black_box(&mut out).copy_from_slice(input); }
            let copy = start.elapsed().as_secs_f64();
            out.copy_from_slice(input);
            f(&mut out);
            ((wall - copy) / f64::from(count), cpu / wall)
        });
        samples.sort_by(|a, b| a.0.total_cmp(&b.0));
        assert!(samples[2].0 > 0.0, "{name} {shape}: the call takes no longer than the copy of its input, run it again");
        (out, samples[2])
    };
    static ROWS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let first = ROWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 2 == 1;
    let early = first.then(|| run(Lib::cabi()));
    let (ob, o) = run(Lib::lapack());
    let (bi, b) = early.unwrap_or_else(|| run(Lib::cabi()));
    let err = check(&format!("{name} {shape} {th}"), &bi, &ob, f64::MAX);
    assert!(err <= bound, "{name} {shape}: relative difference {err:.1e} exceeds {bound:.1e}");
    println!("ROW\t{name}\t{shape}\tf64\t{th}\t{}\t{}\t{:.3}\t{err:.1e}\t{:.1}\t{:.1}", ms(o.0), ms(b.0), o.0 / b.0, o.1, b.1);
}

pub(super) fn rows(th: &str) {
    if th.starts_with("8 ") { return }
    // SAFETY, for every block below: the types are the C signatures of the LP64 routines, and all operands are live,
    // hold what their sizes say and do not overlap.
    for n in [1_000, 1_000_000] {
        let (x, y, d, shape) = (rand(n, 1), rand(n, 2), n as I, format!("{n}"));
        type Dot = unsafe extern "C" fn(I, P, I, P, I) -> f64;
        type Axpy = unsafe extern "C" fn(I, f64, P, I, M, I);
        type Norm = unsafe extern "C" fn(I, P, I) -> f64;
        row("ddot", &shape, th, &[0.0], 1e-9, |lib| { let f: Dot = unsafe { lib.sym("cblas_ddot") }; let (x, y) = (&x, &y); move |out| out[0] = unsafe { f(d, x.as_ptr(), 1, y.as_ptr(), 1) } });
        row("daxpy", &shape, th, &y, 1e-15, |lib| { let f: Axpy = unsafe { lib.sym("cblas_daxpy") }; let x = &x; move |out| unsafe { f(d, 0.5, x.as_ptr(), 1, out.as_mut_ptr(), 1) } });
        row("dnrm2", &shape, th, &[0.0], 1e-13, |lib| { let f: Norm = unsafe { lib.sym("cblas_dnrm2") }; let x = &x; move |out| out[0] = unsafe { f(d, x.as_ptr(), 1) } });
        type Imax = unsafe extern "C" fn(I, P, I) -> usize;
        row("idamax", &shape, th, &[0.0], 0.0, |lib| { let f: Imax = unsafe { lib.sym("cblas_idamax") }; let x = &x; move |out| out[0] = unsafe { f(d, x.as_ptr(), 1) } as f64 });
    }
    let a = rand(2100 * 2000, 3);
    type Gemv = unsafe extern "C" fn(I, I, I, I, f64, P, I, P, I, f64, M, I);
    type Symv = unsafe extern "C" fn(I, I, I, f64, P, I, P, I, f64, M, I);
    type Ger = unsafe extern "C" fn(I, I, I, f64, P, I, P, I, M, I);
    type Trsv = unsafe extern "C" fn(I, I, I, I, I, P, I, M, I);
    for n in [100, 2000] {
        let lead = rows_around(n);
        let (x, y, d, ld, shape) = (rand(n, 4), rand(n, 5), n as I, lead as I, format!("{n}x{n} of {lead}"));
        let mut solid = a.clone();
        for j in 0..n { solid[j + j * lead] = n as f64 }
        for (name, trans) in [("dgemv N", 111), ("dgemv T", 112)] {
            row(name, &shape, th, &y, 1e-12, |lib| { let f: Gemv = unsafe { lib.sym("cblas_dgemv") }; let (a, x) = (&a, &x); move |out| unsafe { f(102, trans, d, d, 0.5, a.as_ptr(), ld, x.as_ptr(), 1, 1.0, out.as_mut_ptr(), 1) } });
        }
        row("dsymv", &shape, th, &y, 1e-12, |lib| { let f: Symv = unsafe { lib.sym("cblas_dsymv") }; let (a, x) = (&a, &x); move |out| unsafe { f(102, 122, d, 0.5, a.as_ptr(), ld, x.as_ptr(), 1, 1.0, out.as_mut_ptr(), 1) } });
        row("dger", &shape, th, &a[..n * lead], 1e-14, |lib| { let f: Ger = unsafe { lib.sym("cblas_dger") }; let (x, y) = (&x, &y); move |out| unsafe { f(102, d, d, 1e-9, x.as_ptr(), 1, y.as_ptr(), 1, out.as_mut_ptr(), ld) } });
        row("dtrsv", &shape, th, &x, 1e-12, |lib| { let f: Trsv = unsafe { lib.sym("cblas_dtrsv") }; let a = &solid; move |out| unsafe { f(102, 122, 111, 131, d, a.as_ptr(), ld, out.as_mut_ptr(), 1) } });
    }
    type Geadd = unsafe extern "C" fn(I, I, I, I, I, f64, P, I, f64, M, I);
    type Omatcopy = unsafe extern "C" fn(I, I, I, I, f64, P, I, M, I);
    let (n, d) = (2048, 2048);
    let (x, y, shape) = (rand(n * n, 13), rand(n * n, 14), format!("{n}x{n} by rows"));
    row("dgeadd", &shape, th, &y, 1e-15, |lib| { let f: Geadd = unsafe { lib.sym("cblas_dgeadd") }; let x = &x; move |out| unsafe { f(101, 111, 111, d, d, 0.5, x.as_ptr(), d, 1.0, out.as_mut_ptr(), d) } });
    row("domatcopy", &shape, th, &y, 1e-15, |lib| { let f: Omatcopy = unsafe { lib.sym("cblas_domatcopy") }; let x = &x; move |out| unsafe { f(101, 111, d, d, 2.0, x.as_ptr(), d, out.as_mut_ptr(), d) } });
    type Gemm = unsafe extern "C" fn(I, I, I, I, I, I, f64, P, I, P, I, f64, M, I);
    type Syrk = unsafe extern "C" fn(I, I, I, I, I, f64, P, I, f64, M, I);
    type Trsm = unsafe extern "C" fn(I, I, I, I, I, I, I, f64, P, I, M, I);
    type Herk = unsafe extern "C" fn(I, I, I, I, I, f64, P, I, f64, M, I);
    type Getrf = unsafe extern "C" fn(I, I, I, M, I, *mut I) -> I;
    type Symm = unsafe extern "C" fn(I, I, I, I, I, f64, P, I, P, I, f64, M, I);
    type Ztrsm = unsafe extern "C" fn(I, I, I, I, I, I, I, P, P, I, M, I);
    type Potrf = unsafe extern "C" fn(I, i8, I, M, I) -> I;
    for n in [100, 1000] {
        let lead = rows_around(n);
        let (b, c, d, ld, shape) = (rand(lead * n, 6), rand(lead * n, 7), n as I, lead as I, format!("{n}x{n} of {lead}"));
        let mut solid = a[..lead * n].to_vec();
        for j in 0..n { solid[j + j * lead] = n as f64 }
        row("dgemm", &shape, th, &c, 1e-12, |lib| { let f: Gemm = unsafe { lib.sym("cblas_dgemm") }; let (a, b) = (&a, &b); move |out| unsafe { f(102, 111, 111, d, d, d, 1.0, a.as_ptr(), ld, b.as_ptr(), ld, 1.0, out.as_mut_ptr(), ld) } });
        row("dsyrk", &shape, th, &c, 1e-12, |lib| { let f: Syrk = unsafe { lib.sym("cblas_dsyrk") }; let a = &a; move |out| unsafe { f(102, 122, 111, d, d, 1.0, a.as_ptr(), ld, 1.0, out.as_mut_ptr(), ld) } });
        row("dtrsm", &shape, th, &c, 1e-12, |lib| { let f: Trsm = unsafe { lib.sym("cblas_dtrsm") }; let a = &solid; move |out| unsafe { f(102, 141, 122, 111, 131, d, d, 1.0, a.as_ptr(), ld, out.as_mut_ptr(), ld) } });
        row("dtrmm", &shape, th, &c, 1e-12, |lib| { let f: Trsm = unsafe { lib.sym("cblas_dtrmm") }; let a = &solid; move |out| unsafe { f(102, 141, 122, 111, 131, d, d, 1.0, a.as_ptr(), ld, out.as_mut_ptr(), ld) } });
        row("dgetrf rows", &shape, th, &solid, 1e-12, |lib| { let f: Getrf = unsafe { lib.sym("LAPACKE_dgetrf") }; let mut piv = vec![0; n]; move |out| assert_eq!(unsafe { f(101, d, d, out.as_mut_ptr(), ld, piv.as_mut_ptr()) }, 0) });
        let order = n.min(200);
        row("dtrsm 0.5", &format!("{order}x{n} of {lead}"), th, &c, 1e-12, |lib| { let f: Trsm = unsafe { lib.sym("cblas_dtrsm") }; let a = &solid; move |out| unsafe { f(102, 141, 122, 111, 131, order as I, d, 0.5, a.as_ptr(), ld, out.as_mut_ptr(), ld) } });
    }
    // Few unknowns and many right-hand sides: less work than it takes to wake a thread.
    for (m, n) in [(1, 128), (4, 128), (16, 1000)] {
        let (mut t, b) = (rand(m * m, 10), rand(m * n, 11));
        for j in 0..m { t[j + j * m] = m as f64 }
        row("dtrsm", &format!("{m}x{n}"), th, &b, 1e-12, |lib| { let f: Trsm = unsafe { lib.sym("cblas_dtrsm") }; let t = &t; move |out| unsafe { f(102, 141, 122, 111, 131, m as I, n as I, 1.0, t.as_ptr(), m as I, out.as_mut_ptr(), m as I) } });
    }
    // Complex numbers are pairs, so a matrix of n complex rows has 2n numbers per column.
    for n in [100, 600] {
        let (d, shape) = (n as I, format!("{n}x{n}"));
        let (z, c) = (rand(2 * n * n, 8), vec![0.0; 2 * n * n]);
        let mut h = vec![0.0; 2 * n * n];
        // SAFETY: as above. H = Z Z* + n I is positive definite.
        unsafe { Lib::lapack().sym::<Herk>("cblas_zherk")(102, 122, 111, d, d, 1.0, z.as_ptr(), d, 0.0, h.as_mut_ptr(), d) }
        for j in 0..n { h[2 * (j + j * n)] += n as f64 }
        row("zherk", &shape, th, &c, 1e-12, |lib| { let f: Herk = unsafe { lib.sym("cblas_zherk") }; let z = &z; move |out| unsafe { f(102, 122, 111, d, d, 1.0, z.as_ptr(), d, 0.0, out.as_mut_ptr(), d) } });
        row("ztrsm", &shape, th, &z, 1e-12, |lib| { let f: Ztrsm = unsafe { lib.sym("cblas_ztrsm") }; let h = &h; move |out| unsafe { f(102, 141, 122, 111, 131, d, d, [1.0, 0.0].as_ptr(), h.as_ptr(), d, out.as_mut_ptr(), d) } });
        row("zpotrf", &shape, th, &h, 1e-12, |lib| { let f: Potrf = unsafe { lib.sym("LAPACKE_zpotrf") }; move |out| assert_eq!(unsafe { f(102, b'L' as i8, d, out.as_mut_ptr(), d) }, 0) });
    }
    // Inverses of an ordinary matrix and of one with a Gaussian kernel, whose inverse decays to almost nothing.
    let n = 1000;
    let ordinary = |i: usize, j: usize| if i == j { 2.0 * n as f64 } else { a[i + j * n] };
    let kernel = |i: usize, j: usize| (((i - j) * (i - j)) as f64 / -8.0).exp() + if i == j { 0.01 } else { 0.0 };
    for (name, entry) in [("dpotri", &ordinary as &dyn Fn(usize, usize) -> f64), ("dpotri kernel", &kernel)] {
        let mut l = vec![0.0; n * n];
        for j in 0..n { for i in j..n { l[i + j * n] = entry(i, j) } }
        // SAFETY: as above.
        unsafe { assert_eq!(Lib::lapack().sym::<Potrf>("LAPACKE_dpotrf")(102, b'L' as i8, n as I, l.as_mut_ptr(), n as I), 0) }
        row(name, "1000x1000", th, &l, 1e-9, |lib| { let f: Potrf = unsafe { lib.sym("LAPACKE_dpotri") }; move |out| assert_eq!(unsafe { f(102, b'L' as i8, n as I, out.as_mut_ptr(), n as I) }, 0) });
    }
    type Con = unsafe extern "C" fn(I, i8, I, P, I, f64, M) -> I;
    type Geqrf = unsafe extern "C" fn(I, I, I, M, I, M) -> I;
    type Syev = unsafe extern "C" fn(I, i8, i8, I, M, I, M) -> I;
    type Geev = unsafe extern "C" fn(I, i8, i8, I, M, I, M, M, M, I, M, I) -> I;
    type Gesvd = unsafe extern "C" fn(I, i8, i8, I, I, M, I, M, M, I, M, I, M) -> I;
    for n in [100, 400] {
        let (d, shape) = (n as I, format!("{n}x{n}"));
        let mut m = rand(n * n, 9);
        for j in 0..n { for i in 0..j { m[i + j * n] = m[j + i * n] } m[j + j * n] += 20.0 * (n as f64).sqrt() }
        // The factors of a well-conditioned symmetric matrix serve both estimates, which may differ by more than rounding.
        let (mut l, mut one) = (m.clone(), 0.0f64);
        for column in m.chunks(n) { one = one.max(column.iter().map(|v| v.abs()).sum()) }
        bismuth::potrf_f64(bismuth::Uplo::Lower, n, &mut l, n).unwrap();
        let (mut lu, mut piv) = (m.clone(), vec![0; n]);
        bismuth::getrf_f64(n, n, &mut lu, n, &mut piv).unwrap();
        row("dpocon", &shape, th, &[0.0], 0.5, |lib| { let f: Con = unsafe { lib.sym("LAPACKE_dpocon") }; let l = &l; move |out| assert_eq!(unsafe { f(102, b'L' as i8, d, l.as_ptr(), d, one, out.as_mut_ptr()) }, 0) });
        row("dgecon", &shape, th, &[0.0], 0.5, |lib| { let f: Con = unsafe { lib.sym("LAPACKE_dgecon") }; let l = &lu; move |out| assert_eq!(unsafe { f(102, b'1' as i8, d, l.as_ptr(), d, one, out.as_mut_ptr()) }, 0) });
        let (b, c) = (rand(n * n, 10), rand(n * n, 11));
        row("dsymm", &shape, th, &c, 1e-12, |lib| { let f: Symm = unsafe { lib.sym("cblas_dsymm") }; let (m, b) = (&m, &b); move |out| unsafe { f(102, 141, 122, d, d, 1.0, m.as_ptr(), d, b.as_ptr(), d, 1.0, out.as_mut_ptr(), d) } });
        let mut tau = vec![0.0; n];
        row("dgeqrf", &shape, th, &m, 1e-11, |lib| { let f: Geqrf = unsafe { lib.sym("LAPACKE_dgeqrf") }; let mut tau = tau.clone(); move |out| assert_eq!(unsafe { f(102, d, d, out.as_mut_ptr(), d, tau.as_mut_ptr()) }, 0) });
        tau.clear();
        // Vectors are computed too, but only the values are compared: `out` holds these and then the matrix, which the
        // routine overwrites. Clearing what it leaves there takes a few microseconds of each call.
        let both: Vec<f64> = vec![0.0; n].into_iter().chain(m.iter().copied()).collect();
        for (name, job) in [("dsyev N", b'N'), ("dsyev V", b'V')] {
            row(name, &shape, th, &both, 1e-12, |lib| {
                let f: Syev = unsafe { lib.sym("LAPACKE_dsyev") };
                move |out| {
                    let (w, m) = out.split_at_mut(n);
                    assert_eq!(unsafe { f(102, job as i8, b'L' as i8, d, m.as_mut_ptr(), d, w.as_mut_ptr()) }, 0);
                    m.fill(0.0);
                }
            });
        }
        if n > 200 { continue }
        // The order of the eigenvalues is free, so their real parts are compared in sorted order.
        let general: Vec<f64> = vec![0.0; n].into_iter().chain(b).collect();
        for (name, job) in [("dgeev N", b'N' as i8), ("dgeev V", b'V' as i8)] {
            row(name, &shape, th, &general, 1e-10, |lib| {
                let f: Geev = unsafe { lib.sym("LAPACKE_dgeev") };
                let (mut im, mut v) = (vec![0.0; n], vec![0.0; n * n]);
                move |out| {
                    let (re, m) = out.split_at_mut(n);
                    assert_eq!(unsafe { f(102, b'N' as i8, job, d, m.as_mut_ptr(), d, re.as_mut_ptr(), im.as_mut_ptr(), v.as_mut_ptr(), d, v.as_mut_ptr(), d) }, 0);
                    re.sort_unstable_by(f64::total_cmp);
                    m.fill(0.0);
                }
            });
        }
        row("dgesvd", &shape, th, &both, 1e-12, |lib| {
            let f: Gesvd = unsafe { lib.sym("LAPACKE_dgesvd") };
            let (mut u, mut v, mut w) = (vec![0.0; n * n], vec![0.0; n * n], vec![0.0; n]);
            move |out| {
                let (s, m) = out.split_at_mut(n);
                assert_eq!(unsafe { f(102, b'A' as i8, b'A' as i8, d, d, m.as_mut_ptr(), d, s.as_mut_ptr(), u.as_mut_ptr(), d, v.as_mut_ptr(), d, w.as_mut_ptr()) }, 0);
                m.fill(0.0);
            }
        });
    }
    // Tall matrices: all left vectors, and only the values.
    for (m, n, job) in [(2000, 50, b'A'), (10_000, 100, b'N')] {
        let (rows, cols, all) = (m as I, n as I, job == b'A');
        let both: Vec<f64> = vec![0.0; n].into_iter().chain(rand(m * n, 10)).collect();
        row(if all { "dgesvd A" } else { "dgesvd N" }, &format!("{m}x{n}"), th, &both, 1e-12, |lib| {
            let f: Gesvd = unsafe { lib.sym("LAPACKE_dgesvd") };
            let (mut u, mut v, mut w) = (vec![0.0; if all { m * m } else { 1 }], vec![0.0; n * n], vec![0.0; n]);
            move |out| {
                let (s, a) = out.split_at_mut(n);
                assert_eq!(unsafe { f(102, job as i8, job as i8, rows, cols, a.as_mut_ptr(), rows, s.as_mut_ptr(), u.as_mut_ptr(), rows, v.as_mut_ptr(), cols, w.as_mut_ptr()) }, 0);
                a.fill(0.0);
            }
        });
    }
    // Band systems with as many diagonals below the main one as above, and one right-hand side.
    type Gbsv = unsafe extern "C" fn(I, I, I, I, I, M, I, *mut I, M, I) -> I;
    let n = 10_000;
    for k in [20, 200] {
        let ld = 3 * k + 1;
        let b = rand(n, 11);
        let both: Vec<f64> = b.iter().copied().chain(rand(ld * n, 12)).collect();
        row("dgbsv", &format!("{n}, {k} + {k} diagonals"), th, &both, 1e-6, |lib| {
            let f: Gbsv = unsafe { lib.sym("LAPACKE_dgbsv") };
            let mut piv = vec![0; n];
            move |out| {
                let (x, a) = out.split_at_mut(n);
                assert_eq!(unsafe { f(102, n as I, k as I, k as I, 1, a.as_mut_ptr(), ld as I, piv.as_mut_ptr(), x.as_mut_ptr(), n as I) }, 0);
                a.fill(0.0);
            }
        });
    }
    // One right-hand side and factors that OpenBLAS computed, so the time is that of the triangular solves.
    type Sytrf = unsafe extern "C" fn(I, i8, I, M, I, *mut I) -> I;
    type Solve = unsafe extern "C" fn(*const i8, *const I, *const I, P, *const I, *const I, M, *const I, *mut I);
    type Gels = unsafe extern "C" fn(I, i8, I, I, I, M, I, M, I) -> I;
    let (n, d, shape) = (1000, 1000, "1000x1000, 1");
    let (mut symmetric, mut general, mut p, mut q) = (a[..n * n].to_vec(), a[..2 * n * n].to_vec(), vec![0; n], vec![0; n]);
    // SAFETY: as above.
    unsafe {
        assert_eq!(Lib::lapack().sym::<Sytrf>("LAPACKE_dsytrf")(102, b'L' as i8, d, symmetric.as_mut_ptr(), d, p.as_mut_ptr()), 0);
        assert_eq!(Lib::lapack().sym::<Getrf>("LAPACKE_zgetrf")(102, d, d, general.as_mut_ptr(), d, q.as_mut_ptr()), 0);
    }
    for (name, symbol, mode, factor, pivots, numbers) in [("dsytrs", "dsytrs_", b'L', &symmetric, &p, n), ("zgetrs", "zgetrs_", b'N', &general, &q, 2 * n)] {
        row(name, shape, th, &a[..numbers], 1e-8, |lib| { let f: Solve = unsafe { lib.sym(symbol) }; move |out| { let mut info = 0; unsafe { f(&(mode as i8), &d, &1, factor.as_ptr(), &d, pivots.as_ptr(), out.as_mut_ptr(), &d, &mut info) }; assert_eq!(info, 0) } });
    }
    // A solve with band factors, also computed by OpenBLAS.
    type Gbtrf = unsafe extern "C" fn(I, I, I, I, I, M, I, *mut I) -> I;
    type Gbtrs = unsafe extern "C" fn(*const i8, *const I, *const I, *const I, *const I, P, *const I, *const I, M, *const I, *mut I);
    let (n, d, k) = (10_000, 10_000, 5);
    let (kd, ld) = (k as I, 3 * k as I + 1);
    let (mut factor, mut p) = (rand((3 * k + 1) * n, 12), vec![0; n]);
    for j in 0..n { factor[j * (3 * k + 1) + 2 * k] += 2.0 * k as f64 }
    // SAFETY: as above.
    unsafe { assert_eq!(Lib::lapack().sym::<Gbtrf>("LAPACKE_dgbtrf")(102, d, d, kd, kd, factor.as_mut_ptr(), ld, p.as_mut_ptr()), 0) }
    row("dgbtrs", "10000, 5 + 5 diagonals, 1", th, &a[..n], 1e-8, |lib| {
        let f: Gbtrs = unsafe { lib.sym("dgbtrs_") };
        let (factor, p) = (&factor, &p);
        move |out| { let mut info = 0; unsafe { f(&(b'N' as i8), &d, &kd, &kd, &1, factor.as_ptr(), &ld, p.as_ptr(), out.as_mut_ptr(), &d, &mut info) }; assert_eq!(info, 0) }
    });
    // `out` holds the right-hand side, whose first rows become the solution, and then the matrix.
    let (m, n) = (1000, 100);
    row("dgels", "1000x100, 1", th, &a[..m * (n + 1)], 1e-10, |lib| {
        let f: Gels = unsafe { lib.sym("LAPACKE_dgels") };
        move |out| {
            let (x, a) = out.split_at_mut(m);
            assert_eq!(unsafe { f(102, b'N' as i8, m as I, n as I, 1, a.as_mut_ptr(), m as I, x.as_mut_ptr(), m as I) }, 0);
            x[n..].fill(0.0);
            a.fill(0.0);
        }
    });
    row("dgelqf", "500x5000", th, &a[..500 * 5000], 1e-10, |lib| { let f: Geqrf = unsafe { lib.sym("LAPACKE_dgelqf") }; let mut tau = vec![0.0; 500]; move |out| assert_eq!(unsafe { f(102, 500, 5000, out.as_mut_ptr(), 500, tau.as_mut_ptr()) }, 0) });
}
