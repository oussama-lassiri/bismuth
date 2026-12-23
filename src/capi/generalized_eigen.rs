use super::*;
use super::complex_lapack::{argument, extent, lapack_info};
use super::eigen::{job, read_c, read_d, read_s, read_z, workspace};
use crate::eigen::generalized::{factor_cells, reduce};
use crate::loops::Scalar;
use crate::number::{Number, Z};

pub(super) unsafe fn compute<T, W: Number, R: Copy>(
    itype: usize, order: Layout, up: Uplo, vectors: bool, n: usize, a: *mut T, lda: usize,
    b: *mut T, ldb: usize, w: *mut R, read: unsafe fn(*const T, bool) -> W,
    write: fn(W) -> T, real: fn(f64) -> R,
) -> BlasInt {
    let pos = |i, j, ld| if order == Layout::RowMajor { i*ld+j } else { j*ld+i };
    // SAFETY: the live triangle extents were validated; callbacks load just the
    // selected initialized cells and only the real component of each diagonal.
    unsafe {
        let result = reduce(itype, up, vectors, n, |i,j| read(a.add(pos(i,j,lda)), i == j),
            |i,j| read(b.add(pos(i,j,ldb)), i == j));
        for (i,j,x) in factor_cells(n, up, &result) { b.add(pos(i,j,ldb)).write_unaligned(write(x)); }
        let (values, basis) = match result.eigen { Ok(value) => value, Err(info) => return info as BlasInt };
        for (i,x) in values.into_iter().enumerate() { w.add(i).write_unaligned(real(x)); }
        if let Some(v) = basis {
            for j in 0..n { for i in 0..n { a.add(pos(i,j,lda)).write_unaligned(write(v[i+j*n])); } }
        }
    }
    0
}

macro_rules! gen_entry {
    ($entry:ident, $t:ty, $r:ty, $factor:expr, $read:ident, $ceil:ident, $write:expr $(, $rwork:ident)?) => {
        #[no_mangle] pub unsafe extern "C" fn $entry(
            it: *const BlasInt, jobz: *const c_char, up: *const c_char, n: *const BlasInt, a: *mut $t,
            lda: *const BlasInt, b: *mut $t, ldb: *const BlasInt, w: *mut $r, work: *mut $t,
            lwork: *const BlasInt, $($rwork: *mut $r,)? info: *mut BlasInt,
        ) {
            if !given(info) { return }
            // SAFETY: ABI caller provides scalar references; query reads no arrays and ordinary solves validate live extents.
            unsafe { lapack_info(const { routine(stringify!($entry)) }, info, || {
                let itype = argument(it, 1, 1)?;
                if itype > 3 { return Err(-1) }
                let vectors = job(rd_ch(jobz)).ok_or(-2)?;
                let up = f_up(rd_ch(up)).ok_or(-3)?;
                let n = argument(n, 0, 4)?;
                let min_ld = (n as BlasInt).max(1);
                let lda = argument(lda, min_ld, 6)?;
                let ldb = argument(ldb, min_ld, 8)?;
                let need = workspace(n as BlasInt, $factor).ok_or(-11)?;
                if !given(lwork) { return Err(-11) }
                let lwork = lwork.read_unaligned();
                if lwork != -1 && lwork < need { return Err(-11) }
                if work.is_null() { return Err(-10) }
                let write: fn(_) -> $t = $write;
                let need = usize::try_from(need).map_err(|_| -11)?;
                work.write_unaligned(write(Scalar::new([f64::from($ceil(need)), 0.0])));
                if lwork == -1 || n == 0 { return Ok(0) }
                extent(a, n, n, lda, 5)?;
                extent(b, n, n, ldb, 7)?;
                extent(w, n, 1, n, 9)?;
                Ok(compute(itype, Layout::ColMajor, up, vectors, n, a, lda, b, ldb, w, $read, write, |x| x as $r))
            }) }
        }
    };
}
gen_entry!(ssygv_, f32, f32, 3, read_s, f32_work_ceil, |x: f64| x as f32);
gen_entry!(dsygv_, f64, f64, 3, read_d, f64_work_ceil, |x: f64| x);
gen_entry!(chegv_, [f32; 2], f32, 2, read_c, f32_work_ceil, |x: Z| x.map(|v| v as f32), _rwork);
gen_entry!(zhegv_, [f64; 2], f64, 2, read_z, f64_work_ceil, |x: Z| x, _rwork);
