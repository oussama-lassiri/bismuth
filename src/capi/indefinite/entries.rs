use super::*;

macro_rules! indefinite {
    ($rf:ident, $rs:ident, $sv:ident, $t:ty, $one:expr, $read:ident, $write:expr) => {
        #[no_mangle] pub unsafe extern "C" fn $rf(
            up: *const c_char, n: *const BlasInt, a: *mut $t, ld: *const BlasInt, ipiv: *mut BlasInt,
            work: *mut $t, lwork: *const BlasInt, info: *mut BlasInt,
        ) {
            if info.is_null() || !info.is_aligned() { return }
            // SAFETY: caller provides scalar arguments; live operand extents are validated below.
            unsafe { lapack_info(const { routine(stringify!($rf)) }, info, || {
                let up = f_up(rd_ch(up)).ok_or(-1)?;
                let n = argument(n,0,2)?;
                let ld = argument(ld,(n as BlasInt).max(1),4)?;
                if workspace(work,lwork,7,$one)? || n == 0 { return Ok(0) }
                extent(a,n,n,ld,3)?;
                extent(ipiv,n,1,n,5)?;
                Ok(factor_matrix(Layout::ColMajor,up,n,a,ld,ipiv,$read,$write))
            }) }
        }

        #[no_mangle] pub unsafe extern "C" fn $rs(
            up: *const c_char, n: *const BlasInt, nrhs: *const BlasInt, a: *const $t, ld: *const BlasInt,
            ipiv: *const BlasInt, b: *mut $t, ldb: *const BlasInt, info: *mut BlasInt,
        ) {
            if info.is_null() || !info.is_aligned() { return }
            // SAFETY: caller provides scalar arguments and initialized factors/RHS at the checked extents.
            unsafe { lapack_info(const { routine(stringify!($rs)) }, info, || {
                let up = f_up(rd_ch(up)).ok_or(-1)?;
                let n = argument(n,0,2)?;
                let nrhs = argument(nrhs,0,3)?;
                let ld = argument(ld,(n as BlasInt).max(1),5)?;
                let ldb = argument(ldb,(n as BlasInt).max(1),8)?;
                if n == 0 || nrhs == 0 { return Ok(0) }
                extent(a,n,n,ld,4)?;
                extent(ipiv,n,1,n,6)?;
                extent(b,n,nrhs,ldb,7)?;
                Ok(solve_matrix(Layout::ColMajor,up,n,nrhs,a,ld,ipiv,b,ldb,$read,$write))
            }) }
        }

        #[no_mangle] pub unsafe extern "C" fn $sv(
            up: *const c_char, n: *const BlasInt, nrhs: *const BlasInt, a: *mut $t, ld: *const BlasInt,
            ipiv: *mut BlasInt, b: *mut $t, ldb: *const BlasInt, work: *mut $t, lwork: *const BlasInt, info: *mut BlasInt,
        ) {
            if info.is_null() || !info.is_aligned() { return }
            // SAFETY: Fortran caller provides validated matrix/scalar storage; query touches WORK(1) only.
            unsafe { lapack_info(const { routine(stringify!($sv)) }, info, || {
                let up = f_up(rd_ch(up)).ok_or(-1)?;
                let n = argument(n,0,2)?;
                let nrhs = argument(nrhs,0,3)?;
                let ld = argument(ld,(n as BlasInt).max(1),5)?;
                let ldb = argument(ldb,(n as BlasInt).max(1),8)?;
                if workspace(work,lwork,10,$one)? || n == 0 { return Ok(0) }
                extent(a,n,n,ld,4)?;
                extent(ipiv,n,1,n,6)?;
                extent(b,n,nrhs,ldb,7)?;
                let status = factor_matrix(Layout::ColMajor,up,n,a,ld,ipiv,$read,$write);
                if status != 0 || nrhs == 0 { return Ok(status) }
                Ok(solve_matrix(Layout::ColMajor,up,n,nrhs,a,ld,ipiv,b,ldb,$read,$write))
            }) }
        }
    };
}
indefinite!(ssytrf_, ssytrs_, ssysv_, f32, 1.0, read_s, |x| x[0] as f32);
indefinite!(dsytrf_, dsytrs_, dsysv_, f64, 1.0, read_d, |x| x[0]);
indefinite!(chetrf_, chetrs_, chesv_, [f32;2], [1.0,0.0], read_c, |x| x.map(|v| v as f32));
indefinite!(zhetrf_, zhetrs_, zhesv_, [f64;2], [1.0,0.0], read_z, |x| x);
