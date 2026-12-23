//! The two loops under the vector and matrix-vector routines: a sum of products and a scaled addition.
//! They take arrays at any address, use AVX2 where the CPU has it, and give the same result on every CPU and at every
//! address and step.
#![cfg_attr(not(feature = "capi"), allow(dead_code))]
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};

/// An element of a vector or matrix. A pair is a complex number.
pub(crate) trait Scalar: Copy + Default + PartialEq {
    const ONE: Self;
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
