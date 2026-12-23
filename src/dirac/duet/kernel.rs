//! AVX2+FMA site kernels for eight inputs side by side.
//!
//! A site stores 24 real components (spin, colour, re/im), each with eight
//! lanes. `f32` lanes fill one register; `f64` kernels handle four lanes per
//! call, so callers invoke them twice with the pointers shifted by four.
#![allow(clippy::too_many_arguments)]
use core::arch::x86_64::*;

/// Distance between consecutive components of a site, in elements.
pub const LANES: usize = 8;

macro_rules! kernels {
    ($module:ident, fn $hop:ident, fn $clover:ident, $T:ty, $V:ty, $set1:ident, $load:ident, $store:ident,
     $add:ident, $sub:ident, $mul:ident, $fmadd:ident, $fnmadd:ident) => {
        mod $module {
            use super::*;

            /// # Safety
            /// AVX2+FMA, and `p` points at a whole site.
            #[inline(always)]
            unsafe fn at(p: *const $T, spin: usize, colour: usize, im: usize) -> $V {
                $load(p.add(((spin * 3 + colour) * 2 + im) * LANES))
            }

            /// Half spinor `psi[H] + phase * psi[Q]`, one colour.
            ///
            /// # Safety
            /// As for `at`; `H` and `Q` are below 4 and `c` below 3.
            #[inline(always)]
            unsafe fn project<const H: usize, const Q: usize, const M: u8>(p: *const $T, c: usize) -> ($V, $V) {
                let (hr, hi) = (at(p, H, c, 0), at(p, H, c, 1));
                let (qr, qi) = (at(p, Q, c, 0), at(p, Q, c, 1));
                match M {
                    0 => ($add(hr, qr), $add(hi, qi)),
                    1 => ($sub(hr, qr), $sub(hi, qi)),
                    2 => ($sub(hr, qi), $add(hi, qr)),
                    _ => ($add(hr, qi), $sub(hi, qr)),
                }
            }

            /// One half spinor: project, multiply by the link (or its adjoint), add to both spin pairs.
            ///
            /// # Safety
            /// AVX2+FMA; `src` is a whole site, `u` a link of 18 numbers and `acc` a whole site that only this call writes.
            #[inline(always)]
            unsafe fn spin<const H: usize, const Q: usize, const PM: u8, const RM: u8, const BACK: bool, const FIRST: bool>(
                src: *const $T, u: *const $T, acc: *mut $T,
            ) {
                let (hr, hi) = project::<H, Q, PM>(src, 0);
                let link = |i: usize, j: usize| {
                    let p = u.add(if BACK { j * 6 + 2 * i } else { i * 6 + 2 * j });
                    ($set1(*p), $set1(*p.add(1)))
                };
                let (mut re, mut im) = ([hr; 3], [hr; 3]);
                for i in 0..3 {
                    let (a, b) = link(i, 0);
                    (re[i], im[i]) = ($mul(a, hr), $mul(a, hi));
                    (re[i], im[i]) = if BACK {
                        ($fmadd(b, hi, re[i]), $fnmadd(b, hr, im[i]))
                    } else {
                        ($fnmadd(b, hi, re[i]), $fmadd(b, hr, im[i]))
                    };
                }
                for j in 1..3 {
                    let (hr, hi) = project::<H, Q, PM>(src, j);
                    for i in 0..3 {
                        let (a, b) = link(i, j);
                        (re[i], im[i]) = ($fmadd(a, hr, re[i]), $fmadd(a, hi, im[i]));
                        (re[i], im[i]) = if BACK {
                            ($fmadd(b, hi, re[i]), $fnmadd(b, hr, im[i]))
                        } else {
                            ($fnmadd(b, hi, re[i]), $fmadd(b, hr, im[i]))
                        };
                    }
                }
                for c in 0..3 {
                    let hi_at = acc.add((H * 3 + c) * 2 * LANES);
                    let lo_at = acc.add((Q * 3 + c) * 2 * LANES);
                    let (r, i) = (re[c], im[c]);
                    if FIRST {
                        let o = $sub(r, r);
                        $store(hi_at, r);
                        $store(hi_at.add(LANES), i);
                        let (lr, li) = match RM {
                            0 => (r, i),
                            1 => ($sub(o, r), $sub(o, i)),
                            2 => ($sub(o, i), r),
                            _ => (i, $sub(o, r)),
                        };
                        $store(lo_at, lr);
                        $store(lo_at.add(LANES), li);
                    } else {
                        $store(hi_at, $add($load(hi_at), r));
                        $store(hi_at.add(LANES), $add($load(hi_at.add(LANES)), i));
                        let (lr, li) = ($load(lo_at), $load(lo_at.add(LANES)));
                        let (lr, li) = match RM {
                            0 => ($add(lr, r), $add(li, i)),
                            1 => ($sub(lr, r), $sub(li, i)),
                            2 => ($sub(lr, i), $add(li, r)),
                            _ => ($add(lr, i), $sub(li, r)),
                        };
                        $store(lo_at, lr);
                        $store(lo_at.add(LANES), li);
                    }
                }
                // Keep sums in memory between half spinors. Otherwise LLVM carries them in
                // registers it does not have and stores every sum twice.
                core::arch::asm!("", options(nostack, preserves_flags));
            }

            /// `acc = sum of (1 -+ gamma) U psi over eight neighbours`, without the factor -1/2.
            /// `src` is ordered t+, t-, x+, x-, y+, y-, z+, z-. `u[0]` holds this site's links in
            /// t, x, y, z (18 reals each); `u[1..]` point at the links arriving from t-, x-, y-, z-.
            ///
            /// # Safety
            /// AVX2+FMA. Every `src` points at a whole site of which the call reads the four lanes from there on (all eight
            /// for `f32`), `u[0]` at 72 numbers, `u[1..]` at 18 each, and `acc` at a site that overlaps none of these.
            #[inline(never)]
            #[target_feature(enable = "avx2,fma")]
            pub unsafe fn $hop(src: &[*const $T; 8], u: &[*const $T; 5], acc: *mut $T) {
                spin::<0, 2, 0, 0, false, true>(src[0], u[0], acc);
                spin::<1, 3, 0, 0, false, true>(src[0], u[0], acc);
                spin::<0, 2, 1, 1, true, false>(src[1], u[1], acc);
                spin::<1, 3, 1, 1, true, false>(src[1], u[1], acc);
                spin::<0, 3, 2, 3, false, false>(src[2], u[0].add(18), acc);
                spin::<1, 2, 2, 3, false, false>(src[2], u[0].add(18), acc);
                spin::<0, 3, 3, 2, true, false>(src[3], u[2], acc);
                spin::<1, 2, 3, 2, true, false>(src[3], u[2], acc);
                spin::<0, 3, 0, 0, false, false>(src[4], u[0].add(36), acc);
                spin::<1, 2, 1, 1, false, false>(src[4], u[0].add(36), acc);
                spin::<0, 3, 1, 1, true, false>(src[5], u[3], acc);
                spin::<1, 2, 0, 0, true, false>(src[5], u[3], acc);
                spin::<0, 2, 2, 3, false, false>(src[6], u[0].add(54), acc);
                spin::<1, 3, 3, 2, false, false>(src[6], u[0].add(54), acc);
                spin::<0, 2, 3, 2, true, false>(src[7], u[4], acc);
                spin::<1, 3, 2, 3, true, false>(src[7], u[4], acc);
            }

            /// Entry (R, C) of one Hermitian 6x6 block times one column's input.
            ///
            /// # Safety
            /// AVX2+FMA; `m` points at the 6 diagonal and 30 off-diagonal numbers of the block.
            #[inline(always)]
            unsafe fn entry<const R: usize, const C: usize>(m: (*const $T, *const $T), v: ($V, $V), s: &mut ($V, $V)) {
                // The first column starts the sums.
                let start = |a: $V| ($mul(a, v.0), $mul(a, v.1));
                let more = |a: $V, s: &($V, $V)| ($fmadd(a, v.0, s.0), $fmadd(a, v.1, s.1));
                if R == C {
                    let a = $set1(*m.0.add(C));
                    *s = if C == 0 { start(a) } else { more(a, s) };
                    return;
                }
                let (lo, hi) = if R < C { (R, C) } else { (C, R) };
                let k = 2 * (lo * (11 - lo) / 2 + hi - lo - 1);
                let a = $set1(*m.1.add(k));
                *s = if C == 0 { start(a) } else { more(a, s) };
                let b = $set1(*m.1.add(k + 1));
                *s = if R < C {
                    ($fnmadd(b, v.1, s.0), $fmadd(b, v.0, s.1))
                } else {
                    ($fmadd(b, v.1, s.0), $fnmadd(b, v.0, s.1))
                };
            }

            /// `H` only makes every copy of this function unique, so that LLVM inlines all of them.
            ///
            /// # Safety
            /// As for `entry`; `v` points at the six components of one chirality.
            #[inline]
            #[target_feature(enable = "avx2,fma")]
            unsafe fn column<const H: usize, const C: usize>(m: (*const $T, *const $T), v: *const $T, s: &mut [($V, $V); 6]) {
                let v = ($load(v.add(2 * C * LANES)), $load(v.add((2 * C + 1) * LANES)));
                entry::<0, C>(m, v, &mut s[0]);
                entry::<1, C>(m, v, &mut s[1]);
                entry::<2, C>(m, v, &mut s[2]);
                entry::<3, C>(m, v, &mut s[3]);
                entry::<4, C>(m, v, &mut s[4]);
                entry::<5, C>(m, v, &mut s[5]);
                // Finish this column before loading the next one. Otherwise LLVM loads all entries
                // first, far more than there are registers.
                let [a, b, c, d, e, f] = s;
                core::arch::asm!("/* {} {} {} {} {} {} {} {} {} {} {} {} */",
                    inout(ymm_reg) a.0, inout(ymm_reg) a.1, inout(ymm_reg) b.0, inout(ymm_reg) b.1,
                    inout(ymm_reg) c.0, inout(ymm_reg) c.1, inout(ymm_reg) d.0, inout(ymm_reg) d.1,
                    inout(ymm_reg) e.0, inout(ymm_reg) e.1, inout(ymm_reg) f.0, inout(ymm_reg) f.1,
                    options(nostack, preserves_flags));
            }

            /// One chirality. Twelve sums stay in registers while walking the columns.
            ///
            /// # Safety
            /// As for the clover kernel below, restricted to one chirality.
            #[inline]
            #[target_feature(enable = "avx2,fma")]
            unsafe fn block<const H: usize>(v: *const $T, m: (*const $T, *const $T), y: *const $T, out: *mut $T, w: *const [$T; 2]) {
                let z = $set1(0.);
                let mut s = [(z, z); 6];
                column::<H, 0>(m, v, &mut s);
                column::<H, 1>(m, v, &mut s);
                column::<H, 2>(m, v, &mut s);
                column::<H, 3>(m, v, &mut s);
                column::<H, 4>(m, v, &mut s);
                column::<H, 5>(m, v, &mut s);
                // Finish one row at a time, so that no sum has to leave its register. The weights are read where they are
                // used: whole-program optimisation passes them by value otherwise, and they wait on the stack.
                let (alpha, beta) = (&raw const (*w)[0], &raw const (*w)[1]);
                macro_rules! put {
                    ($r:literal) => {
                        for (im, s) in IntoIterator::into_iter([s[$r].0, s[$r].1]).enumerate() {
                            let k = (2 * $r + im) * LANES;
                            let s = $mul($set1(alpha.read_volatile()), s);
                            let s = if y.is_null() { s } else { $fmadd($set1(beta.read_volatile()), $load(y.add(k)), s) };
                            $store(out.add(k), s);
                        }
                    };
                }
                put!(0);
                put!(1);
                put!(2);
                put!(3);
                put!(4);
                put!(5);
            }

            /// `out = w[0] * C * v`, plus `w[1] * y` when `y` is not null. `C` is two Hermitian
            /// 6x6 blocks: twelve diagonal reals, then 2 x 15 upper-triangle complex entries.
            /// `out` may equal `y` but must not overlap `v`.
            ///
            /// # Safety
            /// AVX2+FMA; `m` points at 72 numbers, `v`, `out` and a non-null `y` at the 24 components of a site
            /// (the four lanes from there on for `f64`, all eight for `f32`), and `w` at two numbers.
            #[inline(never)]
            #[target_feature(enable = "avx2,fma")]
            pub unsafe fn $clover(v: *const $T, m: *const $T, y: *const $T, out: *mut $T, w: *const [$T; 2]) {
                block::<0>(v, (m, m.add(12)), y, out, w);
                core::arch::asm!("", options(nostack, preserves_flags));
                let y = if y.is_null() { y } else { y.add(12 * LANES) };
                block::<1>(v.add(12 * LANES), (m.add(6), m.add(42)), y, out.add(12 * LANES), w);
            }
        }
        pub use self::$module::{$hop, $clover};
    };
}

kernels!(
    single, fn bismuth_ukr_duet_hop_f32, fn bismuth_ukr_duet_clover_f32, f32, __m256, _mm256_set1_ps, _mm256_loadu_ps,
    _mm256_storeu_ps, _mm256_add_ps, _mm256_sub_ps, _mm256_mul_ps, _mm256_fmadd_ps, _mm256_fnmadd_ps
);
kernels!(
    double, fn bismuth_ukr_duet_hop_f64, fn bismuth_ukr_duet_clover_f64, f64, __m256d, _mm256_set1_pd, _mm256_loadu_pd,
    _mm256_storeu_pd, _mm256_add_pd, _mm256_sub_pd, _mm256_mul_pd, _mm256_fmadd_pd, _mm256_fnmadd_pd
);
