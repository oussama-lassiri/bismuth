//! End-to-end solves from immutable A and B. Scratch, copies and returned
//! solutions count. Time a reused factor separately from complete solves.
use super::*;
use bismuth::{getrf_f64, getrs_f64, solve_f64_auto, SolvePath};
use faer::prelude::Solve;
use oxiblas_lapack::lu::Lu;

type SolveJob<'a> = (&'static str, Box<dyn Fn() -> (Vec<f64>, &'static str) + 'a>);

struct System {
    n: usize,
    cols: usize,
    a: Vec<f64>,
    b: Vec<f64>,
    truth: Vec<f64>,
}

impl System {
    fn new(n: usize, cols: usize, family: &str) -> Self {
        let Case {
            mut a,
            b: mut truth,
            ..
        } = Case::new(Gemm, n, cols, n, 1);
        for x in &mut a {
            *x /= 16. * n as f64;
        }
        for i in 0..n {
            a[i * (n + 1)] += 1.;
        }
        if family != "dominant" {
            // The first two rows have the same maximum index. A nonsingular
            // rotation in the leading block precludes the Jacobi shortcut.
            a[0] = 1.;
            a[1] = -1.;
            a[n] = 1.;
            a[n + 1] = 1.;
        }
        if family == "wide" {
            for x in &mut a {
                *x *= 1e50;
            } // outside the f32 exponent range
        }
        if cols > 1 {
            for x in &mut truth[n..2 * n] {
                *x *= 1e-50;
            }
        }
        let mut b = vec![0.; n * cols];
        for (x, y) in truth.chunks_exact(n).zip(b.chunks_exact_mut(n)) {
            for (&v, col) in x.iter().zip(a.chunks_exact(n)) {
                for (value, &coeff) in y.iter_mut().zip(col) {
                    *value += coeff * v;
                }
            }
        }
        Self {
            n,
            cols,
            a,
            b,
            truth,
        }
    }

    fn verify(&self, x: &[f64]) -> f64 {
        assert_eq!(x.len(), self.truth.len());
        let mut worst = 0f64;
        for (x, y) in x.chunks_exact(self.n).zip(self.truth.chunks_exact(self.n)) {
            let peak = y.iter().fold(0f64, |m, v| m.max(v.abs()));
            for (&v, &expected) in x.iter().zip(y) {
                let err = (v - expected).abs() / peak;
                assert!(err < 1e-11, "solution error {err} exceeds limit");
                worst = worst.max(err);
            }
        }
        worst
    }
}

fn run(sys: &System, family: &str, threads: usize, vendors: &[Vendor], separate: bool) {
    let System {
        n,
        cols,
        ref a,
        ref b,
        ..
    } = *sys;
    let (mut lu, mut piv) = (a.clone(), vec![0; n]);
    let native_only = separate && !vendors.is_empty();
    if !native_only {
        getrf_f64(n, n, &mut lu, n, &mut piv).unwrap();
    }
    let mut jobs: Vec<SolveJob> = vec![
        (
            "bismuth",
            Box::new(|| {
                let (mut x, mut work) = (b.clone(), a.clone());
                bismuth::gesv_f64(n, cols, &mut work, n, &mut vec![0; n], &mut x, n).unwrap();
                (x, "lu")
            }),
        ),
        (
            "bismuth-auto",
            Box::new(|| {
                let (x, _, path) = solve_f64_auto(n, cols, a, b).unwrap();
                let method = match path {
                    SolvePath::Jacobi { .. } => "jacobi",
                    SolvePath::F32Lu => "mixed",
                    SolvePath::F64Lu => "fallback",
                };
                (x, method)
            }),
        ),
        (
            "bismuth-reuse",
            Box::new(|| {
                let mut x = b.clone();
                getrs_f64(NoTrans, n, cols, &lu, n, &piv, &mut x, n);
                (x, "prefactored")
            }),
        ),
    ];
    if native_only {
        jobs.clear();
    } else if threads == 1 && (separate || !vendors.is_empty()) {
        jobs.push((
            "faer",
            Box::new(|| {
                let mut x = b.clone();
                MatRef::from_column_major_slice(a, n, n)
                    .partial_piv_lu()
                    .solve_in_place(MatMut::from_column_major_slice_mut(&mut x, n, cols));
                (x, "lu")
            }),
        ));
        jobs.push((
            "oxiblas",
            Box::new(|| {
                let out = Lu::compute_auto(OR::from_column_major(a, n, n).unwrap())
                    .unwrap()
                    .solve(OR::from_column_major(b, n, cols).unwrap())
                    .unwrap();
                ((0..n * cols).map(|k| out[(k % n, k / n)]).collect(), "lu")
            }),
        ));
    }
    for vendor in vendors {
        if let Some((name, call)) = vendor.solver() {
            jobs.push((name, Box::new(move || (call(n, cols, a, b), "lu"))));
        }
    }
    assert!(!jobs.is_empty(), "selected runtime has no solver");
    for round in 0..=6 {
        let forward = round % 2 == 1;
        for i in 0..jobs.len() {
            let (name, solve) = &jobs[if forward { i } else { jobs.len() - 1 - i }];
            let start = Instant::now();
            let (x, path) = black_box(solve());
            let ns = start.elapsed().as_nanos();
            let error = sys.verify(&x);
            if *name == "bismuth-auto" {
                if family == "wide" {
                    assert_eq!(path, "fallback");
                }
                if family == "rotation" {
                    assert_ne!(path, "jacobi");
                }
            }
            if round > 0 {
                let order = if forward { "forward" } else { "reverse" };
                println!(
                    "{family},{n},{cols},{threads},{name},{path},{round},{order},{ns},{error:e}"
                );
            }
        }
    }
}

pub(super) fn suite(threads: usize, vendors: &[Vendor], sweep: bool, separate: bool) {
    println!("family,n,rhs,threads,provider,path,round,order,ns,max_relative_column_error");
    if sweep {
        for n in [
            301, 320, 352, 372, 373, 374, 384, 416, 448, 480, 511, 512, 1032, 1838,
        ] {
            let sys = System::new(n, 1, "rotation");
            for cap in [1, 2, 4, 8, 24].into_iter().filter(|&v| v <= threads) {
                bismuth::with_max_threads(cap, || run(&sys, "rotation", cap, &[], false));
            }
        }
    } else {
        for (family, n, cols) in [
            ("dominant", 373, 1),
            ("rotation", 373, 1),
            ("wide", 373, 1),
            ("rotation", 373, 16),
            ("rotation", 512, 8),
        ] {
            run(
                &System::new(n, cols, family),
                family,
                threads,
                vendors,
                separate,
            );
        }
    }
}

#[test]
#[should_panic(expected = "solution error")]
fn reject_lost_tiny_column() {
    let s = System::new(8, 2, "rotation");
    let mut x = s.truth.clone();
    x[8..].fill(0.);
    s.verify(&x);
}
