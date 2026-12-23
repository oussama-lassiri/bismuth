use super::{given, BlasInt, Vector};

macro_rules! movement { ($ty:ty, $copy:ident, $fcopy:ident, $swap:ident, $fswap:ident) => {
    #[no_mangle] pub unsafe extern "C" fn $copy(n: BlasInt, x: *const $ty, ix: BlasInt, y: *mut $ty, iy: BlasInt) {
        let (Some(vx), Some(vy)) = (Vector::new(n, x, ix), Vector::new(n, y, iy)) else { return };
        // SAFETY: ABI caller provides readable X and writable Y at the validated live offsets.
        for (i, j) in vx.indices().zip(vy.indices()) { unsafe { y.add(j).write_unaligned(x.add(i).read_unaligned()) } }
    }

    #[no_mangle] pub unsafe extern "C" fn $swap(n: BlasInt, x: *mut $ty, ix: BlasInt, y: *mut $ty, iy: BlasInt) {
        let (Some(vx), Some(vy)) = (Vector::new(n, x, ix), Vector::new(n, y, iy)) else { return };
        // SAFETY: ABI caller provides initialized writable entries.
        for (i, j) in vx.indices().zip(vy.indices()) { unsafe {
            let (p, q) = (x.add(i), y.add(j));
            let old = p.read_unaligned();
            p.write_unaligned(q.read_unaligned());
            q.write_unaligned(old);
        } }
    }

    vector_pair_f77!($fcopy, $copy, $ty, *const $ty);
    vector_pair_f77!($fswap, $swap, $ty, *mut $ty);
}; }

macro_rules! vector_pair_f77 { ($fortran:ident, $cblas:ident, $ty:ty, $x:ty) => {
    #[no_mangle] pub unsafe extern "C" fn $fortran(n: *const BlasInt, x: $x, ix: *const BlasInt, y: *mut $ty, iy: *const BlasInt) {
        if [n, ix, iy].into_iter().any(|p| !given(p)) { return }
        // SAFETY: Fortran callers supply integer pointers by reference; CBLAS checks vector shapes.
        unsafe { $cblas(*n, x, *ix, y, *iy) }
    }
}; }

macro_rules! axpy { ($ty:ty, $alpha:ty, $read:expr, $zero:expr, $update:expr, $pass:expr, $cblas:ident, $fortran:ident) => {
    #[no_mangle] pub unsafe extern "C" fn $cblas(n: BlasInt, al: $alpha, x: *const $ty, ix: BlasInt, y: *mut $ty, iy: BlasInt) {
        if n <= 0 { return }
        let Some(alpha) = ($read)(al) else { return };
        if alpha == $zero { return }
        let (Some(vx), Some(vy)) = (Vector::new(n, x, ix), Vector::new(n, y, iy)) else { return };
        // SAFETY: ABI caller provides an initialized X and initialized writable Y at the validated live offsets.
        for (i, j) in vx.indices().zip(vy.indices()) { unsafe {
            let p = y.add(j);
            p.write_unaligned(($update)(alpha, x.add(i).read_unaligned(), p.read_unaligned()));
        } }
    }

    #[no_mangle] pub unsafe extern "C" fn $fortran(n: *const BlasInt, al: *const $ty, x: *const $ty, ix: *const BlasInt, y: *mut $ty, iy: *const BlasInt) {
        if [n, ix, iy].into_iter().any(|p| !given(p)) || !given(al) { return }
        // SAFETY: Fortran caller provides the scalar arguments by reference.
        unsafe { if *n > 0 { $cblas(*n, ($pass)(al), x, *ix, y, *iy) } }
    }
}; }

macro_rules! scal { ($ty:ty, $scalar:ty, $alpha:ty, $read:expr, $scale:expr, $pass:expr, $cblas:ident, $fortran:ident) => {
    #[no_mangle] pub unsafe extern "C" fn $cblas(n: BlasInt, al: $alpha, x: *mut $ty, inc: BlasInt) {
        if inc <= 0 { return }
        let Some(v) = Vector::new(n, x, inc) else { return };
        let Some(alpha) = ($read)(al) else { return };
        // SAFETY: ABI caller provides initialized writable entries at the validated live offsets.
        for i in v.indices() { unsafe {
            let p = x.add(i);
            p.write_unaligned(($scale)(alpha, p.read_unaligned()));
        } }
    }

    #[no_mangle] pub unsafe extern "C" fn $fortran(n: *const BlasInt, al: *const $scalar, x: *mut $ty, inc: *const BlasInt) {
        if [n, inc].into_iter().any(|p| !given(p)) || !given(al) { return }
        // SAFETY: Fortran caller provides the scalar arguments by reference.
        unsafe { if *n > 0 && *inc > 0 { $cblas(*n, ($pass)(al), x, *inc) } }
    }
}; }

macro_rules! real_updates { ($ty:ty, $axpy:ident, $faxpy:ident, $scal:ident, $fscal:ident) => {
    axpy!($ty, $ty, Some, 0.0, |a, x, y| a * x + y, |p: *const $ty| *p, $axpy, $faxpy);
    scal!($ty, $ty, $ty, Some, |a, x| a * x, |p: *const $ty| *p, $scal, $fscal);
}; }

macro_rules! complex_updates { ($ty:ty, $axpy:ident, $faxpy:ident, $scal:ident, $fscal:ident, $rscal:ident, $frscal:ident) => {
    const _: () = {
        fn mul([ar, ai]: [$ty; 2], [xr, xi]: [$ty; 2]) -> [$ty; 2] {
            [ar * xr - ai * xi, ar * xi + ai * xr]
        }
        fn scalar(p: *const [$ty; 2]) -> Option<[$ty; 2]> {
            if !given(p) { return None }
            // SAFETY: ABI caller passes an initialized complex scalar.
            Some(unsafe { p.read_unaligned() })
        }
        axpy!([$ty; 2], *const [$ty; 2], scalar, [0.0; 2], |a, x, [yr, yi]: [$ty; 2]| {
            let [r, i] = mul(a, x);
            [r + yr, i + yi]
        }, |p| p, $axpy, $faxpy);
        scal!([$ty; 2], [$ty; 2], *const [$ty; 2], scalar, |a: [$ty; 2], x: [$ty; 2]| {
            if a[1] == 0.0 { x.map(|v| a[0] * v) } else { mul(a, x) }
        }, |p| p, $scal, $fscal);
        scal!([$ty; 2], $ty, $ty, Some, |a, [r, i]: [$ty; 2]| [a * r, a * i], |p: *const $ty| *p, $rscal, $frscal);
    };
}; }

movement!(f32, cblas_scopy, scopy_, cblas_sswap, sswap_);
movement!(f64, cblas_dcopy, dcopy_, cblas_dswap, dswap_);
movement!([f32; 2], cblas_ccopy, ccopy_, cblas_cswap, cswap_);
movement!([f64; 2], cblas_zcopy, zcopy_, cblas_zswap, zswap_);
real_updates!(f32, cblas_saxpy, saxpy_, cblas_sscal, sscal_);
real_updates!(f64, cblas_daxpy, daxpy_, cblas_dscal, dscal_);
complex_updates!(f32, cblas_caxpy, caxpy_, cblas_cscal, cscal_, cblas_csscal, csscal_);
complex_updates!(f64, cblas_zaxpy, zaxpy_, cblas_zscal, zscal_, cblas_zdscal, zdscal_);
