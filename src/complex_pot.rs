//! Complex column-major Cholesky: A = L Lᴴ (lower) or Uᴴ U (upper).
//! Only the selected triangle is accessed. Leading dimensions must be at least
//! max(1, rows); nonempty slices need only ld * (cols - 1) + rows elements.

use crate::{cherk, ctrsm, zherk, ztrsm, CTranspose::{ConjTrans, NoTrans}, Diag, Layout, Side, Uplo};

fn check(len: usize, ld: usize, rows: usize, cols: usize) {
    assert!(ld >= rows.max(1), "bismuth::complex_pot: invalid leading dimension");
    if rows > 0 && cols > 0 {
        let need = ld.checked_mul(cols - 1).and_then(|x| x.checked_add(rows));
        assert!(need.is_some_and(|x| x <= len), "bismuth::complex_pot: matrix slice too short");
    }
}

macro_rules! complex_pot {
    ($rf:ident, $part:ident, $rs:ident, $ri:ident, $trsm:ident, $herk:ident, $f:ty) => {
        /// Factors a Hermitian positive-definite matrix in place. The imaginary
        /// input diagonal is ignored. On failure, returns the zero-based pivot
        /// index, leaving the factor of the part before it and the failed real pivot.
        pub fn $rf(uplo: Uplo, n: usize, a: &mut [[$f; 2]], lda: usize) -> Result<(), usize> {
            check(a.len(), lda, n, n);
            let mut left = crate::gather(n, (0..n).map(|j| f64::from(a[j * (lda + 1)][0])));
            // Below this, products in the precision of the matrix lose digits that the loop in double precision keeps.
            let small = f64::from(<$f>::MIN_POSITIVE / <$f>::EPSILON);
            let block = if left.iter().any(|&d| d > 0.0 && d < small) { n } else { 48 };
            $part(uplo, block, &mut left, a, lda)
        }

        /// The diagonal is in `left`. Its squares are subtracted there, one by one and in double precision: next to a
        /// matrix that is not positive definite, their rounded sum could hide a pivot below zero.
        fn $part(uplo: Uplo, block: usize, left: &mut [f64], a: &mut [[$f; 2]], lda: usize) -> Result<(), usize> {
            let (n, lower) = (left.len(), uplo == Uplo::Lower);
            let square = |x: [$f; 2]| { let [re, im] = x.map(f64::from); re * re + im * im };
            if n > block {
                let (half, one) = ((n / 2).next_multiple_of(16), [1.0, 0.0]);
                let (first, left) = left.split_at_mut(half);
                $part(uplo, block, first, a, lda)?;
                let rest = n - half;
                let (side, trans, start, rows, cols) = if lower { (Side::Right, NoTrans, half, rest, half) }
                    else { (Side::Left, ConjTrans, half * lda, half, rest) };
                let copy = |a: &[[$f; 2]], rows: usize, cols: usize| {
                    let mut copy = crate::gather(rows * cols, None);
                    for a in a.chunks(lda).take(cols) { copy.extend_from_slice(&a[..rows]) }
                    copy
                };
                let factor = copy(a, half, half);
                $trsm(Layout::ColMajor, side, uplo, ConjTrans, Diag::NonUnit, rows, cols, one, &factor, half, &mut a[start..], lda);
                let panel = copy(&a[start..], rows, cols);
                for (j, column) in panel.chunks_exact(rows).enumerate() {
                    if lower { for (d, &x) in left.iter_mut().zip(column) { *d -= square(x) } }
                    else { for &x in column { left[j] -= square(x) } }
                }
                let corner = &mut a[half * (lda + 1)..];
                $herk(Layout::ColMajor, uplo, trans, rest, half, -1.0, &panel, rows, 1.0, corner, lda);
                return $part(uplo, block, left, corner, lda).map_err(|j| half + j);
            }
            // Treat the stored triangle as L, conjugating the upper view of U.
            let at = |i, j| if lower { i + j * lda } else { j + i * lda };
            let sign = if lower { 1.0 } else { -1.0 };
            for j in 0..n {
                let jj = at(j, j);
                let d = (0..j).fold(left[j], |d, k| d - square(a[at(j, k)]));
                if d <= 0.0 || !d.is_finite() {
                    a[jj] = [d as $f, 0.0];
                    return Err(j);
                }
                let d = d.sqrt();
                a[jj] = [d as $f, 0.0];
                for i in j + 1..n {
                    let ij = at(i, j);
                    let [mut re, im] = a[ij].map(|x| x as f64);
                    let mut im = sign * im;
                    for k in 0..j {
                        let [xr, xi] = a[at(i, k)].map(|x| x as f64);
                        let [yr, yi] = a[at(j, k)].map(|x| x as f64);
                        re -= xr * yr + xi * yi;
                        im -= sign * (xi * yr - xr * yi);
                    }
                    a[ij] = [(re / d) as $f, (sign * im / d) as $f];
                }
            }
            Ok(())
        }

        /// Solves A X = B in place using a Cholesky factor.
        pub fn $rs(uplo: Uplo, n: usize, nrhs: usize, a: &[[$f; 2]], lda: usize,
                   b: &mut [[$f; 2]], ldb: usize) {
            check(a.len(), lda, n, n);
            check(b.len(), ldb, n, nrhs);
            let order = if uplo == Uplo::Lower { [NoTrans, ConjTrans] } else { [ConjTrans, NoTrans] };
            for trans in order {
                $trsm(Layout::ColMajor, Side::Left, uplo, trans, Diag::NonUnit,
                             n, nrhs, [1.0, 0.0], a, lda, b, ldb);
            }
        }

        /// Inverts A using its Cholesky factor, returning the zero-based index
        /// of a factor diagonal that is zero or not finite, without changing A then.
        pub fn $ri(uplo: Uplo, n: usize, a: &mut [[$f; 2]], lda: usize) -> Result<(), usize> {
            check(a.len(), lda, n, n);
            if n == 0 { return Ok(()) }
            if let Some(j) = (0..n).find(|&j| { let d = a[j + j * lda]; d == [0.0, 0.0] || !d.iter().all(|v| v.is_finite()) }) {
                return Err(j);
            }
            let mut inv = vec![[0.0; 2]; n * n];
            for j in 0..n { inv[j + j * n][0] = 1.0; }
            $rs(uplo, n, n, a, lda, &mut inv, n);
            for j in 0..n {
                inv[j + j * n][1] = 0.0;
                let rows = if uplo == Uplo::Lower { j..n } else { 0..j + 1 };
                a[j * lda + rows.start..j * lda + rows.end]
                    .copy_from_slice(&inv[j * n + rows.start..j * n + rows.end]);
            }
            Ok(())
        }
    };
}

complex_pot!(cpotrf, cpotrf_part, cpotrs, cpotri, ctrsm, cherk, f32);
complex_pot!(zpotrf, zpotrf_part, zpotrs, zpotri, ztrsm, zherk, f64);

#[test]
fn inverses_reject_diagonals_that_are_not_finite() {
    for uplo in [Uplo::Lower, Uplo::Upper] { for bad in [[f64::NAN, 0.], [f64::INFINITY, 0.], [f64::NEG_INFINITY, 0.], [2., f64::NAN], [0., 0.]] {
        let mut a = [[1., 0.], [0.5, 0.], [0.5, 0.], bad];
        let mut b = a.map(|z| z.map(|v| v as f32));
        assert_eq!((zpotri(uplo, 2, &mut a, 2), cpotri(uplo, 2, &mut b, 2)), (Err(1), Err(1)));
        assert!(a[..3] == [[1., 0.], [0.5, 0.], [0.5, 0.]] && b[..3] == [[1., 0.], [0.5, 0.], [0.5, 0.]]);
    } }
}
