use super::{BlasInt, Vector};

fn aligned<T>(p: *const T) -> bool { !p.is_null() && p.is_aligned() }

unsafe fn extreme<T: Copy, R: Copy + PartialOrd>(
    n: BlasInt, x: *const T, inc: BlasInt, smallest: bool, key: fn(T) -> R,
) -> Option<(usize, R)> {
    if inc < 0 { return None }
    let v = Vector::new(n, x, inc)?;
    // SAFETY: ABI caller provides initialized elements at the validated live offsets.
    let mut best = (0, key(unsafe { x.read() }));
    if inc == 0 { return Some(best) }
    for (j, i) in v.indices().enumerate().skip(1) {
        // SAFETY: this live vector element is initialized per the ABI.
        let value = key(unsafe { x.add(i).read() });
        if (smallest && value < best.1) || (!smallest && value > best.1) { best = (j, value) }
    }
    Some(best)
}

macro_rules! sum {
    ($cb:ident, $f:ident, $t:ty, $r:ty, $key:expr) => {
        #[no_mangle] pub unsafe extern "C" fn $cb(n: BlasInt, x: *const $t, inc: BlasInt) -> $r {
            if inc <= 0 { return 0.0 }
            let Some(v) = Vector::new(n, x, inc) else { return 0.0 };
            // SAFETY: ABI caller provides initialized live cells; no gap reads.
            v.indices().map(|i| ($key)(unsafe { x.add(i).read() })).sum()
        }
        fwd!($f, $cb, $t, $r);
    };
}
macro_rules! fwd {
    ($f:ident, $cb:ident, $t:ty, $r:ty) => {
        #[no_mangle] pub unsafe extern "C" fn $f(n: *const BlasInt, x: *const $t, inc: *const BlasInt) -> $r {
            if !aligned(n) || !aligned(inc) { return <$r>::default() }
            // SAFETY: caller provides initialized Fortran scalar references and the live vector.
            unsafe { $cb(*n, x, *inc) }
        }
    };
}
macro_rules! value {
    ($cb:ident, $f:ident, $t:ty, $r:ty, $min:expr, $key:expr) => {
        #[no_mangle] pub unsafe extern "C" fn $cb(n: BlasInt, x: *const $t, inc: BlasInt) -> $r {
            // SAFETY: only the initialized live vector supplied by the caller is read.
            unsafe { extreme(n, x, inc, $min, $key) }.map_or(0.0, |(_, value)| value)
        }
        fwd!($f, $cb, $t, $r);
    };
}
macro_rules! index {
    ($cb:ident, $t:ty, $min:expr, $key:expr $(, $f:ident)?) => {
        #[no_mangle] pub unsafe extern "C" fn $cb(n: BlasInt, x: *const $t, inc: BlasInt) -> usize {
            if inc <= 0 { return 0 }
            // SAFETY: caller supplies the initialized live vector; extreme verifies its layout.
            unsafe { extreme(n, x, inc, $min, $key) }.map_or(0, |(i, _)| i)
        }
        $(
            #[no_mangle] pub unsafe extern "C" fn $f(n: *const BlasInt, x: *const $t, inc: *const BlasInt) -> BlasInt {
                if !aligned(n) || !aligned(inc) { return 0 }
                // SAFETY: initialized Fortran scalar references and caller-supplied live vector.
                unsafe {
                    if *inc <= 0 { return 0 }
                    extreme(*n, x, *inc, $min, $key).map_or(0, |(i, _)| (i + 1) as BlasInt)
                }
            }
        )?
    };
}

sum!(cblas_ssum, ssum_, f32, f32, |x| x);
sum!(cblas_dsum, dsum_, f64, f64, |x| x);
sum!(cblas_scsum, scsum_, [f32; 2], f32, |[r, i]: [f32; 2]| r + i);
sum!(cblas_dzsum, dzsum_, [f64; 2], f64, |[r, i]: [f64; 2]| r + i);
value!(cblas_samin, samin_, f32, f32, true, f32::abs);
value!(cblas_damin, damin_, f64, f64, true, f64::abs);
value!(cblas_samax, samax_, f32, f32, false, f32::abs);
value!(cblas_damax, damax_, f64, f64, false, f64::abs);
index!(cblas_isamin, f32, true, f32::abs, isamin_);
index!(cblas_idamin, f64, true, f64::abs, idamin_);
index!(cblas_ismin, f32, true, |x| x, ismin_);
index!(cblas_idmin, f64, true, |x| x, idmin_);
index!(cblas_ismax, f32, false, |x| x, ismax_);
index!(cblas_idmax, f64, false, |x| x, idmax_);

macro_rules! complex {
    ($t:ty, $min:ident, $fmin:ident, $max:ident, $fmax:ident, $iamin:ident, $fiamin:ident, $imin:ident, $imax:ident,
     $rmin:ident, $rmax:ident) => {
        value!($min, $fmin, [$t; 2], $t, true, |[r, i]: [$t; 2]| r.abs() + i.abs());
        value!($max, $fmax, [$t; 2], $t, false, |[r, i]: [$t; 2]| r.abs() + i.abs());
        index!($iamin, [$t; 2], true, |[r, i]: [$t; 2]| r.abs() + i.abs(), $fiamin);
        // OpenBLAS routes these two CBLAS-only names to the real kernels:
        // N and inc count scalar components of the interleaved buffer.
        #[no_mangle] pub unsafe extern "C" fn $imin(n: BlasInt, x: *const [$t; 2], inc: BlasInt) -> usize {
            // SAFETY: ABI caller provides live scalar components; the real kernel checks their extent.
            unsafe { $rmin(n, x.cast(), inc) }
        }
        #[no_mangle] pub unsafe extern "C" fn $imax(n: BlasInt, x: *const [$t; 2], inc: BlasInt) -> usize {
            // SAFETY: ABI caller provides live scalar components; the real kernel checks their extent.
            unsafe { $rmax(n, x.cast(), inc) }
        }
    };
}
complex!(f32, cblas_scamin, scamin_, cblas_scamax, scamax_, cblas_icamin, icamin_, cblas_icmin, cblas_icmax, cblas_ismin, cblas_ismax);
complex!(f64, cblas_dzamin, dzamin_, cblas_dzamax, dzamax_, cblas_izamin, izamin_, cblas_izmin, cblas_izmax, cblas_idmin, cblas_idmax);

mod update;
