use super::*;

macro_rules! gels_abi {
    ($name:ident, $t:ty, $adjoint:expr, $gels:ident, $value:expr) => {
        #[no_mangle]
        pub unsafe extern "C" fn $name(trans: *const c_char, m: *const BlasInt, n: *const BlasInt, nrhs: *const BlasInt,
                                       a: *mut $t, lda: *const BlasInt, b: *mut $t, ldb: *const BlasInt,
                                       work: *mut $t, lwork: *const BlasInt, info: *mut BlasInt) {
            // SAFETY: arguments follow the Fortran ABI; output-only rows in B need not be initialized.
            unsafe { lapack_info(const { routine(stringify!($name)) }, info, || {
                let trans = match rd_ch(trans) {
                    b'N' => CTranspose::NoTrans,
                    c if c == $adjoint => CTranspose::ConjTrans,
                    _ => return Err(-1),
                };
                let m = argument(m, 0, 2)?;
                let n = argument(n, 0, 3)?;
                let nrhs = argument(nrhs, 0, 4)?;
                let d = m.max(n);
                let lda = argument(lda, (m as BlasInt).max(1), 6)?;
                let ldb = argument(ldb, (d as BlasInt).max(1), 8)?;
                let k = m.min(n);
                let need = k.saturating_add(k.max(nrhs)).max(1);
                if workspace(work, lwork, need, 10, $value)? || nrhs == 0 || d == 0 { return Ok(0) }
                extent(b, d, nrhs, ldb, 7)?;
                let mut rhs = vec![<$t>::default(); d * nrhs];
                if k != 0 {
                    extent(a, m, n, lda, 5)?;
                    let rhs_rows = if trans == CTranspose::NoTrans { m } else { n };
                    copy_cols(b, ldb, rhs.as_mut_ptr(), d, None, rhs_rows, nrhs);
                    let result = $gels(trans, m, n, nrhs,
                                       ColMut::new(a, None, m, n, lda, false).slice(), m, &mut rhs, d);
                    if let Err(i) = result { return Ok((i + 1) as BlasInt) }
                }
                copy_cols(rhs.as_ptr(), d, b, ldb, None, d, nrhs);
                Ok(0)
            }) };
        }
    };
}

gels_abi!(sgels_, f32, b'T', sgels, f32_work_ceil);
gels_abi!(dgels_, f64, b'T', dgels, f64_work_ceil);
gels_abi!(cgels_, [f32; 2], b'C', cgels, |n| [f32_work_ceil(n), 0.0]);
gels_abi!(zgels_, [f64; 2], b'C', zgels, |n| [f64_work_ceil(n), 0.0]);
