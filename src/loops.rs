//! The two loops under the vector and matrix-vector routines: a sum of products and a scaled addition.
//! They take arrays at any address, use AVX2 where the CPU has it, and give the same result on every CPU and at every
//! address and step.
#![cfg_attr(not(feature = "capi"), allow(dead_code))]
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};

/// An element of a vector or matrix. A pair is a complex number.
pub(crate) trait Scalar: Copy + Default + PartialEq {
    const ONE: Self;
    /// Smaller products than this have lost digits.
    const SMALL: f64;
    /// A real number drops the imaginary part.
    fn new(pair: [f64; 2]) -> Self;
    fn pair(self) -> [f64; 2];
    /// Not a number, infinite, or so small that digits are missing: both parts below [`Self::SMALL`], or one of them
    /// below it without being 0.
    #[inline(always)] fn lost(self) -> bool {
        let [a, b] = self.pair().map(f64::abs);
        let short = |v: f64| v != 0.0 && v < Self::SMALL;
        !(a.max(b) >= Self::SMALL && a + b - (a + b) == 0.0) || short(a) || short(b)
    }
    fn add(self, other: Self) -> Self;
    fn mul(self, other: Self) -> Self;
    fn div(self, other: Self) -> Self;
    fn neg(self) -> Self;
    fn conj(self) -> Self;
    fn real(self) -> Self;
    /// The real part of `*p`, without reading the imaginary one.
    /// # Safety
    /// The real part is readable and initialized.
    unsafe fn read_real(p: *const Self) -> Self;
}

macro_rules! scalars { ($($t:ident)*) => { $(
    impl Scalar for $t {
        const ONE: Self = 1.0;
        const SMALL: f64 = ($t::MIN_POSITIVE / $t::EPSILON) as f64;
        #[inline(always)] fn new([v, _]: [f64; 2]) -> Self { v as $t }
        #[inline(always)] fn pair(self) -> [f64; 2] { [self.into(), 0.0] }
        #[inline(always)] fn add(self, other: Self) -> Self { self + other }
        #[inline(always)] fn mul(self, other: Self) -> Self { self * other }
        fn div(self, other: Self) -> Self { self / other }
        #[inline(always)] fn neg(self) -> Self { -self }
        #[inline(always)] fn conj(self) -> Self { self }
        fn real(self) -> Self { self }
        // SAFETY: the caller's.
        unsafe fn read_real(p: *const Self) -> Self { unsafe { p.read_unaligned() } }
    }
    impl Scalar for [$t; 2] {
        const ONE: Self = [1.0, 0.0];
        const SMALL: f64 = $t::SMALL;
        #[inline(always)] fn new(pair: [f64; 2]) -> Self { pair.map(|v| v as $t) }
        #[inline(always)] fn pair(self) -> [f64; 2] { self.map(f64::from) }
        #[inline(always)] fn add(self, [r, i]: Self) -> Self { [self[0] + r, self[1] + i] }
        #[inline(always)] fn mul(self, [r, i]: Self) -> Self { [self[0] * r - self[1] * i, self[0] * i + self[1] * r] }
        fn div(self, other: Self) -> Self { crate::zlu::div(self.map(f64::from), other.map(f64::from)).map(|v| v as $t) }
        #[inline(always)] fn neg(self) -> Self { self.map(|v| -v) }
        #[inline(always)] fn conj(self) -> Self { [self[0], -self[1]] }
        fn real(self) -> Self { [self[0], 0.0] }
        // SAFETY: the caller's; the real part comes first.
        unsafe fn read_real(p: *const Self) -> Self { unsafe { [p.cast::<$t>().read_unaligned(), 0.0] } }
    }
)* } }
scalars!(f32 f64);

/// Runs `f` compiled with AVX2.
/// # Safety
/// The CPU has AVX2.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
pub(crate) unsafe fn on_avx2<R>(f: impl FnOnce() -> R) -> R { f() }

/// Compiles an unsafe call into a function with AVX2, which runs if the CPU has it, and into one without.
macro_rules! fastest { ($call:expr) => { if crate::avx2_fma() { crate::loops::on_avx2(|| $call) } else { $call } }; }

/// Asks for the 256 bytes that a loop will reach after the next kilobyte. In a sum over the columns of a matrix, where the
/// CPU starts to fetch ahead anew for each column, this saves a fifth of the time. The scaled addition gains nothing.
#[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))]
#[inline(always)]
fn ahead<T>(p: *const T) {
    #[cfg(target_arch = "x86_64")]
    for line in 0..4 {
        // SAFETY: a hint, which never faults.
        unsafe { _mm_prefetch::<_MM_HINT_T0>(p.cast::<i8>().wrapping_add(1024 + 64 * line)) }
    }
}

/// Adds every `term(x[i], y[i])` to `start` in an order that depends only on `n`. If that leaves the range of the numbers,
/// it adds them again one after the other, as the loops in textbooks do.
/// # Safety
/// `n` elements, each `step` after the last, are readable and initialized in both arrays.
pub(crate) unsafe fn sum<T: Copy, R: Scalar>(
    start: R, n: usize, (x, sx): (*const T, isize), (y, sy): (*const T, isize), term: impl Fn(T, T) -> R + Copy,
) -> R {
    #[inline(always)]
    unsafe fn run<T: Copy, R: Scalar>(start: R, n: usize, x: *const T, sx: isize, y: *const T, sy: isize, term: impl Fn(T, T) -> R) -> R {
        // Eight registers, then one, then single elements.
        let (wide, narrow) = (256 / size_of::<R>(), 32 / size_of::<R>());
        let mut sums = [R::default(); 64];
        // SAFETY: the caller's; every i is below n.
        let at = |i: usize| unsafe { term(x.offset(i as isize * sx).read_unaligned(), y.offset(i as isize * sy).read_unaligned()) };
        for block in 0..n / wide {
            ahead(x.wrapping_offset((block * wide) as isize * sx));
            for (k, s) in sums[..wide].iter_mut().enumerate() { *s = s.add(at(block * wide + k)) }
        }
        for k in narrow..wide { sums[k % narrow] = sums[k % narrow].add(sums[k]) }
        for block in n / wide * wide / narrow..n / narrow {
            for (k, s) in sums[..narrow].iter_mut().enumerate() { *s = s.add(at(block * narrow + k)) }
        }
        let total = sums[1..narrow].iter().fold(sums[0], |total, &s| total.add(s));
        let total = start.add((n / narrow * narrow..n).fold(total, |total, i| total.add(at(i))));
        if total.add(total.neg()) == R::default() { return total }
        (0..n).fold(start, |total, i| total.add(at(i)))
    }
    if n == 0 { return start } // adding the empty sum would turn a -0 into +0
    // SAFETY: the caller's. Adjacent elements get their own copy of the loop, which can load whole registers.
    unsafe { if (sx, sy) == (1, 1) { fastest!(run(start, n, x, 1, y, 1, term)) } else { run(start, n, x, sx, y, sy, term) } }
}

/// `y[i] += f * x[i]`, or `f * conj(x[i])`.
/// # Safety
/// `n` elements, each `step` after the last, are initialized in both arrays, readable in `x` and writable in `y`.
pub(crate) unsafe fn add_scaled<T: Scalar>(n: usize, f: T, conj: bool, (x, sx): (*const T, isize), (y, sy): (*mut T, isize)) {
    #[inline(always)]
    unsafe fn run<T: Scalar>(n: usize, f: T, conj: bool, x: *const T, sx: isize, y: *mut T, sy: isize) {
        for i in 0..n as isize {
            // SAFETY: the caller's; every i is below n.
            unsafe {
                let (v, p) = (x.offset(i * sx).read_unaligned(), y.offset(i * sy));
                p.write_unaligned(p.read_unaligned().add(f.mul(if conj { v.conj() } else { v })));
            }
        }
    }
    // SAFETY: as in `sum`.
    unsafe { if (sx, sy) == (1, 1) { fastest!(run(n, f, conj, x, 1, y, 1)) } else { run(n, f, conj, x, sx, y, sy) } }
}

/// `add_scaled` of the four arrays at `x` with step one, one after the other for each element of `y`, which is loaded and
/// stored once.
/// # Safety
/// `n` elements are initialized in all arrays, readable at `x` and writable at `y`, which overlaps no `x`.
pub(crate) unsafe fn add_four<T: Scalar>(n: usize, f: [T; 4], conj: bool, x: [*const T; 4], y: *mut T) {
    #[inline(always)]
    unsafe fn run<T: Scalar>(n: usize, f: [T; 4], conj: bool, x: [*const T; 4], y: *mut T) {
        for i in 0..n {
            // SAFETY: the caller's; every i is below n.
            unsafe {
                let term = |k: usize| { let v = x[k].add(i).read_unaligned(); f[k].mul(if conj { v.conj() } else { v }) };
                let p = y.add(i);
                p.write_unaligned(p.read_unaligned().add(term(0)).add(term(1)).add(term(2)).add(term(3)));
            }
        }
    }
    // SAFETY: as in `sum`.
    unsafe { fastest!(run(n, f, conj, x, y)) }
}

/// `start + Σ f a x` over the pairs `(a, x)`, right wherever the result is in range, however large or small the products
/// are on the way: each keeps its power of two apart. It is slow. `None` if a number is not finite.
#[cold]
#[inline(never)]
pub(crate) fn wide_sum<T: Scalar>(start: T, f: T, pairs: impl Iterator<Item = (T, T)>) -> Option<T> {
    /// `v = m 2^e` with `1 <= |m| < 2`, for a finite `v` other than zero.
    fn split(v: f64) -> (f64, i32) {
        let (v, e) = if v.abs() < f64::MIN_POSITIVE { (v * 2f64.powi(64), -64) } else { (v, 0) };
        let bits = v.to_bits();
        (f64::from_bits(bits & !(0x7ff << 52) | 1023 << 52), e + (bits >> 52 & 0x7ff) as i32 - 1023)
    }
    // The real and the imaginary part, each `m 2^e`.
    let mut total = [(0.0, 0); 2];
    let mut add = |part: usize, m: f64, e: i32| {
        let (sum, top) = &mut total[part];
        let shift = |by: i32| if by < -1000 { 0.0 } else { 2f64.powi(by) };
        if *sum == 0.0 { *top = e }
        if e > *top { *sum *= shift(*top - e); *top = e }
        *sum += m * shift(e - *top);
    };
    let finite = |v: [f64; 2]| v[0].is_finite() && v[1].is_finite();
    let (start, f) = (start.pair(), f.pair());
    if !finite(start) || !finite(f) { return None }
    for (part, &v) in start.iter().enumerate() { if v != 0.0 { let (m, e) = split(v); add(part, m, e) } }
    for (a, x) in pairs {
        let (a, x) = (a.pair(), x.pair());
        if !finite(a) || !finite(x) { return None }
        for k in 0..8usize {
            let factors = [f[k & 1], a[k >> 1 & 1], x[k >> 2]];
            if factors.contains(&0.0) { continue }
            let [(f, i), (a, j), (x, k2)] = factors.map(split);
            // The product of so many imaginary units.
            let units = k.count_ones();
            add(units as usize % 2, if units > 1 { -(f * a * x) } else { f * a * x }, i + j + k2);
        }
    }
    Some(T::new(total.map(|(sum, top)| {
        if sum == 0.0 { return 0.0 }
        let (m, e) = split(sum);
        let e = (e + top).clamp(-2000, 2000);
        m * 2f64.powi(e / 2) * 2f64.powi(e - e / 2)
    })))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_sum_keeps_the_sign_of_its_start() {
        let x = [1.0f64];
        for step in [1, 2] {
            // SAFETY: no element is read for n == 0.
            let s = unsafe { sum(-0.0f64, 0, (x.as_ptr(), step), (x.as_ptr(), step), f64::mul) };
            assert_eq!(s.to_bits(), (-0.0f64).to_bits());
        }
        // SAFETY: as above.
        let s = unsafe { sum([-0.0f32; 2], 0, ([[1.0f32; 2]].as_ptr(), 1), ([[1.0f32; 2]].as_ptr(), 1), <[f32; 2]>::mul) };
        assert_eq!(s.map(f32::to_bits), [(-0.0f32).to_bits(); 2]);
    }

    #[test]
    fn a_number_is_lost_if_any_part_lacks_digits() {
        let tiny = f64::MIN_POSITIVE;
        for lost in [0.0, -0.0, tiny, f64::NAN, f64::INFINITY] { assert!(lost.lost(), "{lost}") }
        for kept in [1.0, -1.0, <f64 as Scalar>::SMALL, f64::MAX] { assert!(!kept.lost(), "{kept}") }
        for lost in [[1.0, tiny], [tiny, 1.0], [-tiny, -1.0], [1.0, f64::NAN], [f64::NAN, 1.0], [0.0, 0.0]] {
            assert!(lost.lost(), "{lost:?}");
        }
        for kept in [[1.0, 0.0], [0.0, -1.0], [1.0, -0.0], [2.0, 3.0]] { assert!(!kept.lost(), "{kept:?}") }
        assert!([1.0f32, 1e-40].lost() && !1.0f32.lost() && [1e-40f32, 0.0].lost());
    }
}
