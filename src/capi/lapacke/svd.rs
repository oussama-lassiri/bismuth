use super::*;
use super::super::svd::*;
use crate::svd::SvdVectors;

macro_rules! lapacke_svd {
    ($entry:ident, $middle:ident, $call:ident, $f77:ident, $t:ty, $r:ty, $nan:expr $(, $rwork:ident)?) => {
        #[no_mangle]
        pub unsafe extern "C" fn $entry(layout: c_int, ju: c_char, jv: c_char, m: BlasInt, n: BlasInt,
            a: *mut $t, lda: BlasInt, s: *mut $r, u: *mut $t, ldu: BlasInt, vt: *mut $t, ldvt: BlasInt,
            superb: *mut $r) -> BlasInt {
            $(let $rwork = core::ptr::null_mut();)?
            // SAFETY: LAPACKE supplies the live A cells and the advertised outputs; unused vector pointers may be null.
            unsafe { $call(true, layout, ju, jv, m, n, a, lda, s, u, ldu, vt, ldvt,
                            core::ptr::null_mut(), 0, superb $(, $rwork)?) }
        }

        #[no_mangle]
        pub unsafe extern "C" fn $middle(layout: c_int, ju: c_char, jv: c_char, m: BlasInt, n: BlasInt,
            a: *mut $t, lda: BlasInt, s: *mut $r, u: *mut $t, ldu: BlasInt, vt: *mut $t, ldvt: BlasInt,
            work: *mut $t, lwork: BlasInt $(, $rwork: *mut $r)?) -> BlasInt {
            // SAFETY: LAPACKE supplies workspace, including at least one entry on query.
            unsafe { $call(false, layout, ju, jv, m, n, a, lda, s, u, ldu, vt, ldvt,
                            work, lwork, core::ptr::null_mut() $(, $rwork)?) }
        }

        unsafe fn $call(high: bool, layout: c_int, ju: c_char, jv: c_char, m: BlasInt, n: BlasInt, a: *mut $t, lda: BlasInt,
            s: *mut $r, u: *mut $t, ldu: BlasInt, vt: *mut $t, ldvt: BlasInt, work: *mut $t, lwork: BlasInt, superb: *mut $r
            $(, $rwork: *mut $r)?) -> BlasInt {
            run(const { routine(stringify!($f77)) }, || {
                let layout = checked_layout(layout)?;
                let left = svd_job((ju as u8).to_ascii_uppercase()).ok_or(-2)?;
                let right = svd_job((jv as u8).to_ascii_uppercase()).filter(|x| !(left.1 && x.1)).ok_or(-3)?;
                nonnegative(&[(m, -4), (n, -5)])?;
                let a = Matrix::new(a, layout, (m, n), lda, -7)?;
                let k = a.m.min(a.n);
                let uc = svd_count(left, a.m, k);
                let vr = svd_count(right, a.n, k);
                let us = if left.0 == SvdVectors::None || left.1 { (0, 0) } else { (m, uc as BlasInt) };
                let vs = if right.0 == SvdVectors::None || right.1 { (0, 0) } else { (vr as BlasInt, n) };
                let u = Matrix::new(u, layout, us, ldu, -10)?;
                let vt = Matrix::new(vt, layout, vs, ldvt, -12)?;
                let omit_tall = if m >= n { left.0 == SvdVectors::None } else { right.0 == SvdVectors::None };
                let need = svd_work(a.m, a.n, omit_tall, size_of::<$t>() != size_of::<$r>());
                let mut allocated = Vec::new();
                let (work, lwork) = if high {
                    let lwork = BlasInt::try_from(need).map_err(|_| WORK_MEMORY_ERROR)?;
                    allocated = zeros(need, WORK_MEMORY_ERROR)?;
                    (allocated.as_mut_ptr(), lwork)
                } else {
                    if lwork != -1 && usize::try_from(lwork).ok().is_none_or(|x| x < need) { return Err(-14) }
                    if work.is_null() { return Err(-13) }
                    (work, lwork)
                };
                let mut info = 0;
                // SAFETY: query reads only scalars; otherwise transpose only initialized A and never read U/VT.
                unsafe {
                    if lwork == -1 || k == 0 {
                        $f77(&ju, &jv, &m, &n, a.p, &a.col_ld(), s, u.p, &u.col_ld(),
                             vt.p, &vt.col_ld(), work, &lwork, $($rwork,)? &mut info);
                        return Ok(shifted(info));
                    }
                    if high { a.check_nan(None, None, $nan)?; }
                    u.require_storage()?;
                    vt.require_storage()?;
                    let (acopy, ap) = a.col(None, None)?;
                    let (ubuf, up) = output(&u)?;
                    let (vbuf, vp) = output(&vt)?;
                    $f77(&ju, &jv, &m, &n, ap, &a.col_ld(), s, up, &u.col_ld(), vp, &vt.col_ld(),
                         work, &lwork, $($rwork,)? &mut info);
                    if info == 0 {
                        if left.1 || right.1 { a.store(&acopy, None, None); }
                        u.store(&ubuf, None, None);
                        vt.store(&vbuf, None, None);
                        // Jacobi has no bidiagonal superdiagonal on successful exit.
                        if !superb.is_null() {
                            for i in 0..k - 1 { superb.add(i).write_unaligned(0.0); }
                        }
                    }
                }
                drop(allocated);
                Ok(shifted(info))
            })
        }
    };
}

pub(super) fn output<T: Copy + Default>(a: &Matrix<T>) -> Result<(Vec<T>, *mut T), BlasInt> {
    if a.layout == Layout::ColMajor || a.m == 0 || a.n == 0 { return Ok((Vec::new(), a.p)) }
    let mut copy = zeros(a.m * a.n, TRANSPOSE_MEMORY_ERROR)?;
    let ptr = copy.as_mut_ptr();
    Ok((copy, ptr))
}

lapacke_svd!(LAPACKE_sgesvd, LAPACKE_sgesvd_work, s_core, sgesvd_, f32, f32, f32::is_nan);
lapacke_svd!(LAPACKE_dgesvd, LAPACKE_dgesvd_work, d_core, dgesvd_, f64, f64, f64::is_nan);
lapacke_svd!(LAPACKE_cgesvd, LAPACKE_cgesvd_work, c_core, cgesvd_, [f32; 2], f32, |z| z[0].is_nan() || z[1].is_nan(), rwork);
lapacke_svd!(LAPACKE_zgesvd, LAPACKE_zgesvd_work, z_core, zgesvd_, [f64; 2], f64, |z| z[0].is_nan() || z[1].is_nan(), rwork);
