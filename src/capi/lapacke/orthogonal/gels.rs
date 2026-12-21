use super::*;
use super::super::super::orthogonal::gels::*;

macro_rules! orth_gels {
    ($entry:ident, $work_entry:ident, $t:ty, $adjoint:expr, $nan:expr, $gels:ident) => {
        orth_entry!($entry, $work_entry, |high, layout, trans: c_char, m: BlasInt, n: BlasInt, r: BlasInt,
                    a: *mut $t, lda: BlasInt, b: *mut $t, ldb: BlasInt; work, lwork: $t| {
            let layout = checked_layout(layout)?;
            let normal = match (trans as u8).to_ascii_uppercase() {
                b'N' => true,
                c if c == $adjoint => false,
                _ => return Err(-2),
            };
            nonnegative(&[(m, -3), (n, -4), (r, -5)])?;
            let a = Matrix::new(a, layout, (m, n), lda, -7)?;
            let b = Matrix::new(b, layout, (m.max(n), r), ldb, -9)?;
            let k = m.min(n);
            let need = k.checked_add(k.max(r)).ok_or(-11)?.max(1);
            let (_work, work, lwork) = prepare_work(high, need, work, lwork, -11)?;
            let mut info = 0;
            // SAFETY: LAPACKE supplies all A cells and only the input rows of B need be readable.
            unsafe {
                if lwork == -1 {
                    $gels(&trans, &m, &n, &r, a.p, &a.col_ld(), b.p, &b.col_ld(), work, &lwork, &mut info);
                    return Ok(shifted(info));
                }
                b.require_storage()?;
                if r == 0 { return Ok(0) }
                let rows = if normal { m } else { n };
                if high && k != 0 {
                    a.check_nan(None, None, $nan)?;
                    Matrix::new(b.p, layout, (rows, r), ldb, -9)?.check_nan(None, None, $nan)?;
                }
                let (acopy, ap) = a.col(None, None)?;
                let row = layout == Layout::RowMajor;
                let mut bcopy = if row { zeros(b.m * b.n, TRANSPOSE_MEMORY_ERROR)? } else { Vec::new() };
                if row && k != 0 {
                    for j in 0..b.n {
                        for i in 0..rows as usize { bcopy[j * b.m + i] = b.read(i, j, None); }
                    }
                }
                let bp = if row { bcopy.as_mut_ptr() } else { b.p };
                $gels(&trans, &m, &n, &r, ap, &a.col_ld(), bp, &b.col_ld(), work, &lwork, &mut info);
                if info >= 0 { a.store(&acopy, None, None); }
                if info == 0 { b.store(&bcopy, None, None); }
            }
            Ok(shifted(info))
        });
    };
}

orth_gels!(LAPACKE_sgels, LAPACKE_sgels_work, f32, b'T', f32::is_nan, sgels_);
orth_gels!(LAPACKE_dgels, LAPACKE_dgels_work, f64, b'T', f64::is_nan, dgels_);
orth_gels!(LAPACKE_cgels, LAPACKE_cgels_work, [f32; 2], b'C', |z| z[0].is_nan() || z[1].is_nan(), cgels_);
orth_gels!(LAPACKE_zgels, LAPACKE_zgels_work, [f64; 2], b'C', |z| z[0].is_nan() || z[1].is_nan(), zgels_);
