use super::*;
use crate::eigen::decompose;
use crate::loops::Scalar;
use crate::number::{Number, Z};

pub(super) fn job(c: u8) -> Option<bool> {
    match c.to_ascii_uppercase() { b'N' => Some(false), b'V' => Some(true), _ => None }
}

pub(super) fn workspace(n: BlasInt, factor: BlasInt) -> Option<BlasInt> {
    if n <= 1 { Some(1.max(factor * n - 1)) } else { n.checked_mul(factor)?.checked_sub(1) }
}

/// Caller provides a validated extent and only the selected cells initialized;
/// W and, if vectors are requested, the full active matrix are writable.
pub(super) unsafe fn driver<T, W: Number, R: Copy>(
    order: Layout, uplo: Uplo, vectors: bool, n: usize, a: *mut T, ld: usize, w: *mut R,
    read: unsafe fn(*const T, bool) -> W, write: fn(W) -> T, real: fn(f64) -> R,
) -> BlasInt {
    let offset = |i, j| if order == Layout::RowMajor { i*ld+j } else { j*ld+i };
    // SAFETY: decompose calls the reader exclusively for selected cells.
    let result = decompose(n, uplo, vectors, |i, j| unsafe { read(a.add(offset(i, j)), i == j) });
    let (values, basis) = match result { Ok(r) => r, Err(info) => return info as BlasInt };
    // SAFETY: caller provides writable W and (when requested) active A cells.
    unsafe {
        for (i, value) in values.into_iter().enumerate() { w.add(i).write_unaligned(real(value)); }
        if let Some(basis) = basis {
            for j in 0..n { for i in 0..n { a.add(offset(i, j)).write_unaligned(write(basis[i+j*n])); } }
        }
    }
    0
}

macro_rules! readers {
    ($read:ident, $read_complex:ident, $real:ty) => {
        pub(super) unsafe fn $read(p: *const $real, _: bool) -> f64 {
            // SAFETY: caller provides a readable scalar.
            unsafe { f64::from(p.read_unaligned()) }
        }
        pub(super) unsafe fn $read_complex(p: *const [$real; 2], diag: bool) -> Z {
            // SAFETY: the diagonal's real component is initialized; only off-diagonals have both components.
            unsafe { if diag { [f64::from(p.cast::<$real>().read_unaligned()), 0.0] } else { p.read_unaligned().map(f64::from) } }
        }
    };
}
readers!(read_s, read_c, f32);
readers!(read_d, read_z, f64);

macro_rules! eigen_entry {
    ($name:ident, $t:ty, $r:ty, $factor:expr, $read:ident, $ceil:ident, $write:expr $(, $rwork:ident)?) => {
        #[no_mangle] pub unsafe extern "C" fn $name(
            jobz: *const c_char, up: *const c_char, n: *const BlasInt, a: *mut $t, ld: *const BlasInt,
            w: *mut $r, work: *mut $t, lwork: *const BlasInt, $($rwork: *mut $r,)? info: *mut BlasInt,
        ) {
            if !given(info) { return }
            // SAFETY: caller supplies the non-null scalar references. The query branch only writes WORK(1).
            ffi_info(const { routine(stringify!($name)) }, info, |info| unsafe {
                let status = (|| {
                    let vectors = job(rd_ch(jobz)).ok_or(-1)?;
                    let up = f_up(rd_ch(up)).ok_or(-2)?;
                    if n.is_null() { return Err(-3) }
                    let n = n.read_unaligned();
                    if n < 0 { return Err(-3) }
                    if ld.is_null() || ld.read_unaligned() < n.max(1) { return Err(-5) }
                    let (Ok(size), Ok(ld)) = (usize::try_from(n), usize::try_from(ld.read_unaligned())) else { return Err(-5) };
                    let need = workspace(n, $factor).ok_or(-8)?;
                    if !given(lwork) { return Err(-8) }
                    let lwork = lwork.read_unaligned();
                    if lwork != -1 && lwork < need { return Err(-8) }
                    if work.is_null() { return Err(-7) }
                    let convert: fn(_) -> $t = $write;
                    let need = usize::try_from(need).map_err(|_| -8)?;
                    work.write_unaligned(convert(Scalar::new([f64::from($ceil(need)), 0.0])));
                    if lwork == -1 || n == 0 { return Ok(0) }
                    if !valid_extent::<$t>(size, size, ld) { return Err(-5) }
                    if a.is_null() { return Err(-4) }
                    if w.is_null() { return Err(-6) }
                    Ok(driver(Layout::ColMajor, up, vectors, size, a, ld, w, $read, convert, |x| x as $r))
                })();
                set_info(info, status.unwrap_or_else(|e| e));
            });
        }
    };
}
eigen_entry!(ssyev_, f32, f32, 3, read_s, f32_work_ceil, |x: f64| x as f32);
eigen_entry!(dsyev_, f64, f64, 3, read_d, f64_work_ceil, |x: f64| x);
eigen_entry!(cheev_, [f32; 2], f32, 2, read_c, f32_work_ceil, |x: Z| x.map(|v| v as f32), _rwork);
eigen_entry!(zheev_, [f64; 2], f64, 2, read_z, f64_work_ceil, |x: Z| x, _rwork);
