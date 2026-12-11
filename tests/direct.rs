//! Direct-path coverage: column-major NN with m % MR == 0 (MR 8 f64, 16 f32), n % 4 == 0, k <= 128, plus row-major
//! NN shapes lib.rs maps onto it. Results only, vs OpenBLAS, with tests/correctness.rs rules and tolerance:
//! no NaN (C all-NaN when beta == 0), err <= tol, C padding bit-identical, A/B padding NaN, minimal BLAS lengths.
#[path = "../src/ffi_openblas.rs"]
mod ffi_openblas;

use bismuth::{gemm_f32, gemm_f64, Layout, Transpose, Transpose::NoTrans};

type Gemm<T> = fn(Layout, Transpose, Transpose, usize, usize, usize, T, &[T], usize, &[T], usize, T, &mut [T], usize);
type Blas<T> = fn(bool, bool, bool, usize, usize, usize, T, &[T], usize, &[T], usize, T, &mut [T], usize);
type Shape = (usize, usize, usize);
const C_SENTINEL: f64 = -7777.25;

/// splitmix64 mapped to [-1, 1), as in tests/correctness.rs.
fn unit(s: &mut u64) -> f64 {
    *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9); z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

/// Runs every shape x alpha {1, -1, 2.37} x beta {0, 1, 2.37} x {tight, padded (3, 5, 7)} ld.
fn run<T: Copy + Into<f64>>(eps: f64, cast: fn(f64) -> T, gemm: Gemm<T>, blas: Blas<T>, col: &[Shape], row: &[Shape]) {
    static ONCE: std::sync::Once = std::sync::Once::new(); ONCE.call_once(|| ffi_openblas::set_num_threads(1));
    let (mut fails, mut total, mut seed) = (Vec::new(), 0, 0xD1EC_7000u64);
    let shapes = col.iter().map(|&s| (Layout::ColMajor, s)).chain(row.iter().map(|&s| (Layout::RowMajor, s)));
    for (layout, (m, n, k)) in shapes {
        for (alpha, beta, pad) in [1.0, -1.0, 2.37].into_iter().flat_map(|a| [0.0, 1.0, 2.37].into_iter()
            .flat_map(move |b| [(0, 0, 0), (3, 5, 7)].into_iter().map(move |p| (a, b, p)))) {
            let rm = layout == Layout::RowMajor; // st: (minor, major, ld) of a stored rows x cols matrix.
            let st = |r: usize, c: usize, p: usize| if rm { (c, r, c + p) } else { (r, c, r + p) };
            let (sa, sb, sc) = (st(m, k, pad.0), st(k, n, pad.1), st(m, n, pad.2));
            let logical = |s: (usize, usize, usize), i: usize| i % s.2 < s.0;
            let mut fill = |s: (usize, usize, usize), p: f64| -> Vec<T> {
                (0..s.2 * (s.1 - 1) + s.0).map(|i| cast(if logical(s, i) { unit(&mut seed) } else { p })).collect()
            };
            let (a, b, c0) = (fill(sa, f64::NAN), fill(sb, f64::NAN), fill(sc, C_SENTINEL));
            let amax = |s, v: &[T]| (0..v.len()).filter(|&i| logical(s, i)).fold(0.0f64, |x, i| x.max(v[i].into().abs()));
            let init = |v: f64| -> Vec<T> { (0..c0.len()).map(|i| if logical(sc, i) && beta == 0.0 { cast(v) } else { c0[i] }).collect() };
            let (mut want, mut got) = (init(0.0), init(f64::NAN));
            blas(rm, false, false, m, n, k, cast(alpha), &a, sa.2, &b, sb.2, cast(beta), &mut want, sc.2);
            gemm(layout, NoTrans, NoTrans, m, n, k, cast(alpha), &a, sa.2, &b, sb.2, cast(beta), &mut got, sc.2);
            let c_norm = if beta == 0.0 { 0.0 } else { amax(sc, &c0) };
            let tol = eps * (k as f64).sqrt() * (amax(sa, &a) * amax(sb, &b) * cast(alpha).into().abs() + c_norm * cast(beta).into().abs());
            let mut err: Result<f64, String> = Ok(0.0);
            for (i, (g, w)) in got.iter().map(|&x| x.into()).zip(want.iter().map(|&x| x.into())).enumerate() {
                err = err.and_then(|e: f64| match (logical(sc, i), g, w) {
                    (false, g, _) if g.to_bits() != C_SENTINEL.to_bits() => Err(format!("C padding modified at {i}: {g}")),
                    (false, ..) => Ok(e),
                    (_, _, w) if w.is_nan() => Err(format!("OpenBLAS NaN at {i}; harness bug")),
                    (_, g, _) if g.is_nan() => Err(format!("NaN in C at {i} (beta == 0 must not read C)")),
                    _ => Ok(e.max((g - w).abs())),
                });
            }
            total += 1;
            let why = match err { Ok(e) if e <= tol => continue, Ok(e) => format!("err {e:e} > tol {tol:e}"), Err(w) => w };
            fails.push(format!("{layout:?} {m}x{n}x{k} a={alpha} b={beta} pad={pad:?}: {why}"));
        }
    }
    assert!(fails.is_empty(), "{} of {total} cases failed:\n{}", fails.len(), fails[..fails.len().min(10)].join("\n"));
}

#[test]
fn direct_shapes_f64() {
    let col = [(8, 4, 1), (16, 16, 16), (32, 32, 32), (64, 64, 64), (16, 4096, 64), (4096, 16, 64), (48, 100, 7), (128, 4, 31), (16, 8, 128), (24, 12, 128)];
    run::<f64>(1e-12, |x| x, gemm_f64, ffi_openblas::dgemm, &col, &[(4, 16, 9), (100, 48, 128), (12, 32, 1)]);
}

#[test]
fn direct_shapes_f32() {
    let col = [(16, 4, 1), (16, 16, 16), (32, 32, 32), (64, 64, 64), (16, 4096, 64), (4096, 16, 64), (32, 100, 7), (128, 4, 31), (16, 8, 128), (32, 12, 128)];
    run::<f32>(1e-4, |x| x as f32, gemm_f32, ffi_openblas::sgemm, &col, &[(4, 32, 9), (100, 64, 128), (12, 32, 1)]);
}
