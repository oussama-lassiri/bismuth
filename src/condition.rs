//! Reciprocal condition numbers from existing LU or Cholesky factors.
//! Accumulate the inverse norm over blocks of solves without storing an inverse.

use crate::{zgetrs, zpotrs, CTranspose, Uplo};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ConditionNorm { One, Infinity }

#[derive(Clone, Copy)]
enum Factor { Lu(ConditionNorm), Cholesky(Uplo) }

type Z = [f64; 2];
const ZERO: Z = [0.0, 0.0];

fn condition<T: Copy>(kind: Factor, n: usize, a: &[T], lda: usize, anorm: f64, get: fn(T) -> Z) -> f64 {
    assert!(lda >= n.max(1));
    if n == 0 { return 1.0 }
    assert!(lda.checked_mul(n - 1).and_then(|v| v.checked_add(n)).is_some_and(|v| v <= a.len()));
    if anorm.is_nan() || anorm < 0.0 { return f64::NAN }
    if anorm == 0.0 || anorm.is_infinite() { return 0.0 }

    let mut factor = vec![ZERO; n * n];
    for j in 0..n {
        let rows = match kind {
            Factor::Lu(_) => 0..n,
            Factor::Cholesky(Uplo::Lower) => j..n,
            Factor::Cholesky(Uplo::Upper) => 0..j + 1,
        };
        for i in rows {
            let item = get(a[i + j * lda]);
            if !item.iter().all(|v| v.is_finite()) { return f64::NAN }
            factor[i + j * n] = item;
        }
    }
    if (0..n).any(|j| factor[j * (n + 1)] == ZERO) { return 0.0 }

    // Right multiplication by the original LU pivot permutation only permutes
    // columns of the inverse and therefore preserves both supported norms.
    let piv = if let Factor::Lu(_) = kind { (0..n).collect() } else { Vec::new() };
    let infinity = matches!(kind, Factor::Lu(ConditionNorm::Infinity));
    let mut row_sums = if infinity { vec![0.0; n] } else { Vec::new() };
    let block = n.min(16);
    let mut rhs = vec![ZERO; n * block];
    // Solve with a scaled identity. This avoids overflow on reciprocals of
    // subnormal pivots and leaves headroom even when rcond is subnormal.
    let seed = (anorm * 2f64.powi(-512)).max(f64::from_bits(1));
    let mut max_col: f64 = 0.0;
    for start in (0..n).step_by(block) {
        let width = block.min(n - start);
        let b = &mut rhs[..n * width];
        b.fill(ZERO);
        for j in 0..width { b[j * n + start + j][0] = seed; }
        match kind {
            Factor::Lu(_) => zgetrs(CTranspose::NoTrans, n, width, &factor, n, &piv, b, n),
            Factor::Cholesky(uplo) => zpotrs(uplo, n, width, &factor, n, b, n),
        }
        for col in b.chunks_exact(n) {
            let mut sum = 0.0;
            for (i, &[re, im]) in col.iter().enumerate() {
                let v = re.hypot(im);
                // Factors were finite; a nonfinite solve signals insufficient
                // representable range, never a reliable positive reciprocal.
                if !v.is_finite() { return 0.0 }
                if infinity { row_sums[i] += v; } else { sum += v; }
            }
            max_col = max_col.max(sum);
        }
    }
    let inverse = if infinity { row_sums.into_iter().fold(0.0, f64::max) } else { max_col };
    if inverse == 0.0 { 0.0 } else { (seed / anorm) / inverse }
}

macro_rules! condition_api {
    ($ge:ident, $po:ident, $t:ty, $r:ty, $get:expr) => {
        /// Returns 1/(norm(A) * norm(inv(A))) from packed LU factors.
        pub fn $ge(norm: ConditionNorm, n: usize, a: &[$t], lda: usize, anorm: $r) -> $r {
            condition(Factor::Lu(norm), n, a, lda, f64::from(anorm), $get) as $r
        }

        /// Returns the reciprocal one-norm condition number from a Cholesky factor.
        pub fn $po(uplo: Uplo, n: usize, a: &[$t], lda: usize, anorm: $r) -> $r {
            condition(Factor::Cholesky(uplo), n, a, lda, f64::from(anorm), $get) as $r
        }
    };
}

condition_api!(sgecon, spocon, f32, f32, |x| [x as f64, 0.0]);
condition_api!(dgecon, dpocon, f64, f64, |x| [x, 0.0]);
condition_api!(cgecon, cpocon, [f32; 2], f32, |x| x.map(f64::from));
condition_api!(zgecon, zpocon, Z, f64, |x| x);
