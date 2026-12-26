use super::*;
use crate::capi::diagnostic::invalid;

fn bad_symm(name: Routine, order: c_int, sd: c_int, up: c_int,
    m: BlasInt, n: BlasInt, lda: BlasInt, ldb: BlasInt, ldc: BlasInt) -> bool {
    let size_a = if sd == 141 { m } else { n };
    let (m, n) = if order == 101 { (n, m) } else { (m, n) };
    invalid(name, &[(0, layout(order).is_none()), (1, side(sd).is_none()), (2, uplo(up).is_none()),
        (3, m < 0), (4, n < 0), (7, lda < size_a.max(1)), (9, ldb < m.max(1)), (12, ldc < m.max(1))])
}

macro_rules! complete_diag {
    (symmetric, $a:expr, $ld:expr, $copy:expr, $n:expr) => {};
    (hermitian, $a:expr, $ld:expr, $copy:expr, $n:expr) => {
        for i in 0..$n { $copy[i * $n + i] = [std::ptr::addr_of!((*$a.add(i * $ld + i))[0]).read_unaligned(), 0.0]; }
    };
}

macro_rules! symm {
    ($cblas:ident, $fortran:ident, $ty:ty, $mode:ident, $gemm:ident, $tr:ident, $one:expr,
     $kind:ident, $strict:expr, $mirror:expr, $mul:expr) => {
    #[no_mangle] pub unsafe extern "C" fn $cblas(
        order: c_int, sd: c_int, up: c_int, m: BlasInt, n: BlasInt, al: scalar_type!($mode, $ty),
        a: *const $ty, lda: BlasInt, b: *const $ty, ldb: BlasInt, be: scalar_type!($mode, $ty), c: *mut $ty, ldc: BlasInt,
    ) {
        ffi(|| {
            if bad_symm(const { routine(stringify!($cblas)) }, order, sd, up, m, n, lda, ldb, ldc) { return }
            let (Some(lay), Some(sd), Some(up)) = (layout(order), side(sd), uplo(up)) else { return };
            if m <= 0 || n <= 0 { return }
            let (Ok(m), Ok(n), Ok(lda), Ok(ldb), Ok(ldc)) =
                (usize::try_from(m), usize::try_from(n), usize::try_from(lda), usize::try_from(ldb), usize::try_from(ldc)) else { return };
            let d = if sd == Side::Left { m } else { n };
            let (minor, major) = storage(lay, m, n);
            if lda < d || ldb < minor || ldc < minor { return }
            let zero = <$ty>::default();
            // SAFETY: ABI caller provides scalar arguments and live matrix cells; A is copied before
            // C is written, B is only borrowed beside a C apart from it, and ignored cells are never read.
            unsafe {
                let (alpha, beta) = (value!($mode, al), value!($mode, be));
                if alpha == zero && beta == $one { return }
                if !valid(c, minor, major, ldc) { return }
                if alpha == zero {
                    scale_rect(lay, m, n, ldc, c, zero, beta == zero, |x| ($mul)(beta, x));
                    return;
                }
                if !valid(a, d, d, lda) || !valid(b, minor, major, ldb) { return }
                let part = stored_uplo(lay, up);
                let mut sa = tri_ref(a, d, lda, part, $strict);
                let mirror: fn($ty) -> $ty = $mirror;
                // Square tiles keep both the cells read and the cells written close together.
                const TILE: usize = 32;
                for jt in (0..d).step_by(TILE) { for it in (0..d).step_by(TILE) {
                    for j in jt..d.min(jt + TILE) {
                        let rows = if part == Uplo::Upper { 0..j } else { j + 1..d };
                        for i in rows.start.max(it)..rows.end.min(it + TILE) { sa[i * d + j] = mirror(sa[j * d + i]); }
                    }
                } }
                // A is complete and private from here on, so C may lie over it.
                complete_diag!($kind, a, lda, sa, d);
                let span = |ld| dims(Layout::ColMajor, minor, major, ld);
                let aliased = overlaps(b, span(ldb), c, span(ldc));
                let mut sc = if beta == zero && (aliased || !is_packed(c, minor, major, ldc)) {
                    ColMut::zeroed(c, None, minor, major, ldc)
                } else {
                    // In place C is packed and apart from B; with beta zero it is written before it is borrowed.
                    if beta == zero { scale_rect(lay, m, n, ldc, c, zero, true, |x| x) }
                    ColMut::new(c, None, minor, major, ldc, aliased)
                };
                let sb = col_ref(b, minor, major, ldb);
                let ((lhs, ldl), (rhs, ldr)) = if sd == Side::Left { ((&sa[..], d), (&sb[..], minor)) } else { ((&sb[..], minor), (&sa[..], d)) };
                $gemm(lay, $tr::NoTrans, $tr::NoTrans, m, n, d, alpha, lhs, ldl, rhs, ldr, beta, sc.slice(), minor);
            }
        });
    }

    #[no_mangle] pub unsafe extern "C" fn $fortran(
        sd: *const c_char, up: *const c_char, m: *const BlasInt, n: *const BlasInt, al: *const $ty, a: *const $ty,
        lda: *const BlasInt, b: *const $ty, ldb: *const BlasInt, be: *const $ty, c: *mut $ty, ldc: *const BlasInt,
    ) {
        if [m, n, lda, ldb, ldc].iter().any(|&p| !given(p)) { return }
        // SAFETY: ABI caller supplies the non-null scalar arguments; CBLAS validates matrix storage.
        unsafe {
            let s = f_flag(rd_ch(sd), b'L', b'R', (141, 142)).unwrap_or(0);
            let u = f_flag(rd_ch(up), b'U', b'L', (121, 122)).unwrap_or(0);
            let (m, n, lda, ldb, ldc) = (*m, *n, *lda, *ldb, *ldc);
            if bad_symm(const { routine(stringify!($fortran)) }, 102, s, u, m, n, lda, ldb, ldc)
                || m == 0 || n == 0 { return }
            $cblas(102, s, u, m, n, forwarded!($mode, al), a, lda, b, ldb, forwarded!($mode, be), c, ldc);
        }
    }
}; }

symm!(cblas_ssymm, ssymm_, f32, val, gemm_f32, Transpose, 1.0, symmetric, false, |x| x, |a, b| a * b);
symm!(cblas_dsymm, dsymm_, f64, val, gemm_f64, Transpose, 1.0, symmetric, false, |x| x, |a, b| a * b);
macro_rules! complex { ($cb:ident, $f:ident, $ty:ty, $g:ident, $kind:ident, $strict:expr, $mirror:expr) => {
    symm!($cb, $f, [$ty; 2], ptr, $g, CTranspose, [1.0, 0.0], $kind, $strict, $mirror,
        |a: [$ty; 2], b: [$ty; 2]| [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]);
}; }
complex!(cblas_csymm, csymm_, f32, cgemm, symmetric, false, |x| x);
complex!(cblas_zsymm, zsymm_, f64, zgemm, symmetric, false, |x| x);
complex!(cblas_chemm, chemm_, f32, cgemm, hermitian, true, |x| [x[0], -x[1]]);
complex!(cblas_zhemm, zhemm_, f64, zgemm, hermitian, true, |x| [x[0], -x[1]]);
