//! Optional Linux benchmark consumer. All adapters use the same borrowed column-major data.
use bismuth::{CTranspose, Layout::ColMajor, Transpose::NoTrans};
use bytemuck::{cast_slice, cast_slice_mut};
use faer::{
    linalg::matmul::{
        self,
        triangular::{self, BlockStructure::*},
    },
    Accum, MatMut, MatRef, Par,
};
use num_complex::Complex64;
use oxiblas_blas::level3::{
    self as ox,
    trsm::{Trans, Uplo},
};
use oxiblas_matrix::{MatMut as OM, MatRef as OR};
use std::{hint::black_box, time::Instant};

mod native;
#[path = "../../src/bin/bench/meson.rs"]
mod replay;
mod solves;
use native::Vendor;
#[derive(Clone, Copy, Debug, PartialEq)]
enum Op {
    Gemm,
    Transposed,
    Complex,
    Syrk,
    Batch,
}
use Op::*;

struct Case {
    op: Op,
    m: usize,
    n: usize,
    k: usize,
    count: usize,
    a: Vec<f64>,
    b: Vec<f64>,
}
impl Case {
    fn new(op: Op, m: usize, n: usize, k: usize, count: usize) -> Self {
        let lanes = if op == Complex { 2 } else { 1 };
        let mut state = 0x9E3779B97F4A7C15u64;
        let mut values = |len: usize| {
            (0..len * lanes * count)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    ((state >> 11) as f64) * 2f64.powi(-52) - 1.
                })
                .collect()
        };
        Self {
            op,
            m,
            n,
            k,
            count,
            a: values(m * k),
            b: values(n * k),
        }
    }
    fn reference(&self) -> Vec<f64> {
        let &Self {
            op,
            m,
            n,
            k,
            count,
            ref a,
            ref b,
        } = self;
        let mut out = vec![0.; m * n * count * if op == Complex { 2 } else { 1 }];
        for q in 0..count {
            for j in 0..n {
                for p in 0..k {
                    for i in (if op == Syrk { j } else { 0 })..m {
                        let (x, y, z) = (
                            q * m * k + p * m + i,
                            q * n * k + j * k + p,
                            q * m * n + j * m + i,
                        );
                        if op == Transposed {
                            out[z] += a[i * k + p] * b[y];
                        } else if op == Complex {
                            out[2 * z] += a[2 * x] * b[2 * y] - a[2 * x + 1] * b[2 * y + 1];
                            out[2 * z + 1] += a[2 * x + 1] * b[2 * y] + a[2 * x] * b[2 * y + 1];
                        } else {
                            out[z] += a[x] * if op == Syrk { a[p * m + j] } else { b[y] };
                        }
                    }
                }
            }
        }
        if op == Transposed {
            for x in &mut out {
                *x = -1.25 * *x + 0.5;
            }
        }
        out
    }
    fn bi(&self, c: &mut [f64]) {
        let &Self {
            op,
            m,
            n,
            k,
            count,
            ref a,
            ref b,
        } = self;
        match op {
            Transposed => bismuth::gemm_f64(
                ColMajor,
                bismuth::Transpose::Trans,
                NoTrans,
                m,
                n,
                k,
                -1.25,
                a,
                k,
                b,
                k,
                0.5,
                c,
                m,
            ),
            Gemm => bismuth::gemm_f64(
                ColMajor, NoTrans, NoTrans, m, n, k, 1., a, m, b, k, 0., c, m,
            ),
            Complex => bismuth::zgemm(
                ColMajor,
                CTranspose::NoTrans,
                CTranspose::NoTrans,
                m,
                n,
                k,
                [1., 0.],
                cast_slice(a),
                m,
                cast_slice(b),
                k,
                [0.; 2],
                cast_slice_mut(c),
                m,
            ),
            Syrk => bismuth::syrk_f64(
                ColMajor,
                bismuth::Uplo::Lower,
                NoTrans,
                n,
                k,
                1.,
                a,
                n,
                0.,
                c,
                n,
            ),
            Batch => bismuth::gemm_strided_batched_f64(
                ColMajor,
                NoTrans,
                NoTrans,
                m,
                n,
                k,
                1.,
                a,
                m,
                m * k,
                b,
                k,
                n * k,
                0.,
                c,
                m,
                m * n,
                count,
            ),
        }
    }
    fn faer(&self, c: &mut [f64]) {
        let &Self {
            op,
            m,
            n,
            k,
            ref a,
            ref b,
            ..
        } = self;
        if op == Transposed {
            for v in c.iter_mut() {
                *v *= 0.5;
            }
            matmul::matmul(
                MatMut::from_column_major_slice_mut(c, m, n),
                Accum::Add,
                MatRef::from_column_major_slice(a, k, m).transpose(),
                MatRef::from_column_major_slice(b, k, n),
                -1.25,
                Par::Seq,
            );
        } else if op == Complex {
            let lhs = MatRef::<Complex64>::from_column_major_slice(cast_slice(a), m, k);
            let rhs = MatRef::<Complex64>::from_column_major_slice(cast_slice(b), k, n);
            matmul::matmul(
                MatMut::from_column_major_slice_mut(cast_slice_mut(c), m, n),
                Accum::Replace,
                lhs,
                rhs,
                Complex64::new(1., 0.),
                Par::Seq,
            );
        } else {
            let lhs = MatRef::from_column_major_slice(a, m, k);
            let out = MatMut::from_column_major_slice_mut(c, m, n);
            if op == Syrk {
                triangular::matmul(
                    out,
                    TriangularLower,
                    Accum::Replace,
                    lhs,
                    Rectangular,
                    lhs.transpose(),
                    Rectangular,
                    1.,
                    Par::Seq,
                );
            } else {
                matmul::matmul(
                    out,
                    Accum::Replace,
                    lhs,
                    MatRef::from_column_major_slice(b, k, n),
                    1.,
                    Par::Seq,
                );
            }
        }
    }
    fn oxi(&self, c: &mut [f64]) {
        let &Self {
            op,
            m,
            n,
            k,
            ref a,
            ref b,
            ..
        } = self;
        if op == Transposed {
            ox::gemm(
                -1.25,
                OR::from_column_major(a, k, m).unwrap().transpose(),
                OR::from_column_major(b, k, n).unwrap(),
                0.5,
                OM::from_column_major(c, m, n).unwrap(),
            );
        } else if op == Complex {
            ox::gemm3m_c64(
                1.0.into(),
                OR::from_column_major(cast_slice(a), m, k).unwrap(),
                OR::from_column_major(cast_slice(b), k, n).unwrap(),
                0.0.into(),
                OM::from_column_major(cast_slice_mut(c), m, n).unwrap(),
            );
        } else {
            let lhs = OR::from_column_major(a, m, k).unwrap();
            let out = OM::from_column_major(c, m, n).unwrap();
            if op == Syrk {
                ox::syrk(Uplo::Lower, Trans::NoTrans, 1., lhs, 0., out).unwrap();
            } else {
                ox::gemm(1., lhs, OR::from_column_major(b, k, n).unwrap(), 0., out);
            }
        }
    }
}

fn verify(expected: &[f64], c: &[f64], k: usize, label: &str) -> f64 {
    assert_eq!(expected.len(), c.len());
    let mut error = 0f64;
    for (i, (x, y)) in c.iter().zip(expected).enumerate() {
        let delta = (x - y).abs();
        assert!(
            delta <= 1e-12 * (k as f64).sqrt(),
            "{label} cell {i}: {x} vs {y}"
        );
        error = error.max(delta);
    }
    error
}

type Runner<'a> = (String, Box<dyn Fn(&mut [f64]) + 'a>);
fn run(case: &Case, vendors: &[Vendor], threads: usize, outer: bool, separate: bool) {
    let want = case.reference();
    let mut dst = vec![0.; want.len()];
    let mut jobs: Vec<Runner> = vec![("bismuth".into(), Box::new(|c| case.bi(c)))];
    if threads == 1 && case.op != Batch {
        jobs.push(("faer".into(), Box::new(|c| case.faer(c))));
        jobs.push(("oxiblas".into(), Box::new(|c| case.oxi(c))));
    }
    if separate && !vendors.is_empty() {
        jobs.clear();
    }
    for vendor in vendors {
        vendor.add(case, threads, outer, &mut jobs);
    }
    assert!(jobs.len() > usize::from(!separate), "no applicable control");
    let Case {
        op, m, n, k, count, ..
    } = case;
    for round in 0..=6 {
        let order = if round % 2 == 1 { "forward" } else { "reverse" };
        for i in 0..jobs.len() {
            let (name, call) = &jobs[if round % 2 == 1 {
                i
            } else {
                jobs.len() - 1 - i
            }];
            dst.fill(if *op == Transposed { 1. } else { 0. });
            let start = Instant::now();
            call(black_box(&mut dst));
            let elapsed = start.elapsed().as_nanos();
            let error = verify(&want, black_box(&dst), *k, name);
            if round > 0 {
                println!("{op:?},{m},{n},{k},{count},{threads},{name},{round},{order},{elapsed},{error:e}");
            }
        }
    }
}

fn main() {
    let threads = std::thread::available_parallelism().unwrap().get();
    let mode = std::env::args().nth(1);
    if mode.as_deref() == Some("--meson-standard") {
        let args: Vec<_> = std::env::args().skip(2).collect();
        return replay::run_with(&args, bismuth::complex::meson_correlators);
    }
    if matches!(mode.as_deref(), Some("--meson" | "--vendor-meson")) {
        let args: Vec<_> = std::env::args().skip(2).collect();
        if mode.as_deref() == Some("--meson") {
            return replay::run(&args);
        }
        let vendors = Vendor::load(threads, false);
        assert_eq!(
            vendors.len(),
            1,
            "set exactly one of MKL_LIB, OB_LIB and BLIS_LIB"
        );
        return replay::run_with(&args, |n, s, t, f, r, work, out| {
            vendors[0].table(n, s, t, f, r, work, out)
        });
    }
    // Separate Rust and native worker pools even during warmup.
    let separate = mode.as_deref() == Some("--separate");
    let mode = if separate {
        std::env::args().nth(2)
    } else {
        mode
    };
    assert!(std::env::args().len() <= 2 + usize::from(separate));
    let outer = match mode.as_deref() {
        Some("--sweep") if !separate => return solves::suite(threads, &[], true, false),
        Some("--solves") => {
            let vendors = Vendor::load(threads, false);
            assert!(
                !separate || vendors.len() <= 1,
                "select at most one runtime"
            );
            return solves::suite(threads, &vendors, false, separate);
        }
        Some("--outer") => true,
        None => false,
        _ => panic!("expected no arguments, --sweep, --solves or --outer"),
    };
    let vendors = Vendor::load(threads, outer);
    assert!(
        !separate || vendors.len() <= 1,
        "select at most one runtime"
    );
    println!("op,m,n,k,count,threads,provider,round,order,ns,max_abs_error");
    if !outer {
        for m in [52, 53, 54] {
            run(
                &Case::new(Transposed, m, 176, 202, 1),
                &vendors,
                threads,
                false,
                separate,
            );
        }
        run(
            &Case::new(Gemm, 53, 176, 202, 1),
            &vendors,
            threads,
            false,
            separate,
        );
        for n in [128, 372, 373, 374, 512] {
            for op in [Gemm, Complex, Syrk] {
                run(
                    &Case::new(op, n, n, n, 1),
                    &vendors,
                    threads,
                    false,
                    separate,
                );
            }
        }
    }
    if (separate && vendors.is_empty()) || vendors.iter().any(|v| v.batch.is_some() || outer) {
        for (n, count) in [(16, 4096), (32, 1024), (64, 256)] {
            run(
                &Case::new(Batch, n, n, n, count),
                &vendors,
                threads,
                outer,
                separate,
            );
        }
    }
}

#[test]
#[should_panic(expected = "cell 0")]
fn reject_wrong_first_sample() {
    for sample in [0., 1., 1.] {
        verify(&[1.], &[sample], 1, "probe");
    }
}
