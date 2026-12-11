//! Register-blocked AVX2+FMA micro-kernels (SPEC.md section 6). Packed panels in, one MR x NR tile out.

use core::arch::x86_64::*;

pub const MR: usize = 8;
pub const NR: usize = 6;
pub const MR32: usize = 16;

/// C[0..8, 0..6] = alpha * (A_panel x B_panel) + beta * C
/// # Safety
/// CPU has AVX2+FMA; `a` is readable for `8*k` doubles ((i, p) at `a[8*p + i]`), `b` for `6*k` ((p, j) at `b[6*p + j]`);
/// `c + j*ldc .. c + j*ldc + 8` is readable and writable for every j in 0..6. With `beta == 0.0`, C is never read.
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn bismuth_ukr_f64_8x6(k: usize, a: *const f64, b: *const f64, c: *mut f64, ldc: usize, alpha: f64, beta: f64) {
    // k-loop holds 16 ymm (12 acc, 2 A, 1 broadcast, alpha); a beta value would spill, so beta scales C first.
    macro_rules! tile {
        ($cj:ident, $acc:ident, $va:ident => $out:expr) => {{
            let mut acc = [[_mm256_setzero_pd(); 2]; NR]; // acc[j][h]: rows 4h..4h+4 of column j
            let (mut a, mut b) = (a, b);
            for _ in 0..k {
                // SAFETY: caller guarantees 8*k doubles at `a`, 6*k at `b`; p < k keeps a[0..8], b[0..6] in bounds.
                unsafe {
                    let (a0, a1) = (_mm256_loadu_pd(a), _mm256_loadu_pd(a.add(4)));
                    _mm_prefetch::<_MM_HINT_T0>(a.wrapping_add(64) as *const i8); // 512 B ahead; never faults, wrapping_add: defined past the panel
                    for (j, col) in acc.iter_mut().enumerate() {
                        let bj = _mm256_broadcast_sd(&*b.add(j));
                        col[0] = _mm256_fmadd_pd(a0, bj, col[0]);
                        col[1] = _mm256_fmadd_pd(a1, bj, col[1]);
                    }
                    (a, b) = (a.add(MR), b.add(NR));
                }
            }
            let $va = _mm256_set1_pd(alpha);
            for j in 0..2 * NR {
                // SAFETY: caller guarantees 8 read/writable doubles at c + col*ldc for col = j/2 < 6.
                unsafe {
                    let ($cj, $acc) = (c.add((j / 2) * ldc + 4 * (j % 2)), acc[j / 2][j % 2]);
                    $out
                }
            }
        }};
    }
    // SAFETY: a prefetch is only a hint, and c + j*ldc, c + j*ldc + 7 lie in the caller's tile (see # Safety).
    for j in 0..NR { unsafe { for o in [0, 7] { _mm_prefetch::<_MM_HINT_T0>(c.add(j * ldc + o) as *const i8) } } }
    if beta == 0.0 { // C may hold NaN: store alpha*acc, never load C.
        tile!(cj, acc, va => _mm256_storeu_pd(cj, _mm256_mul_pd(va, acc)))
    } else {
        if beta != 1.0 {
            let vb = _mm256_set1_pd(beta);
            for j in 0..2 * NR {
                // SAFETY: as in the epilogue.
                unsafe {
                    let cj = c.add((j / 2) * ldc + 4 * (j % 2));
                    _mm256_storeu_pd(cj, _mm256_mul_pd(vb, _mm256_loadu_pd(cj)));
                }
            }
        }
        tile!(cj, acc, va => _mm256_storeu_pd(cj, _mm256_fmadd_pd(va, acc, _mm256_loadu_pd(cj))))
    }
}

/// C[0..16, 0..6] = alpha * (A_panel x B_panel) + beta * C
/// # Safety
/// CPU has AVX2+FMA; `a` is readable for `16*k` floats ((i, p) at `a[16*p + i]`), `b` for `6*k` ((p, j) at `b[6*p + j]`);
/// `c + j*ldc .. c + j*ldc + 16` is readable and writable for every j in 0..6. With `beta == 0.0`, C is never read.
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn bismuth_ukr_f32_16x6(k: usize, a: *const f32, b: *const f32, c: *mut f32, ldc: usize, alpha: f32, beta: f32) {
    // k-loop holds 16 ymm (12 acc, 2 A, 1 broadcast, alpha); a beta value would spill, so beta scales C first.
    macro_rules! tile {
        ($cj:ident, $acc:ident, $va:ident => $out:expr) => {{
            let mut acc = [[_mm256_setzero_ps(); 2]; NR]; // acc[j][h]: rows 8h..8h+8 of column j
            let (mut a, mut b) = (a, b);
            for _ in 0..k {
                // SAFETY: caller guarantees 16*k floats at `a`, 6*k at `b`; p < k keeps a[0..16], b[0..6] in bounds.
                unsafe {
                    let (a0, a1) = (_mm256_loadu_ps(a), _mm256_loadu_ps(a.add(8)));
                    _mm_prefetch::<_MM_HINT_T0>(a.wrapping_add(128) as *const i8); // 512 B ahead; never faults, wrapping_add: defined past the panel
                    for (j, col) in acc.iter_mut().enumerate() {
                        let bj = _mm256_broadcast_ss(&*b.add(j));
                        col[0] = _mm256_fmadd_ps(a0, bj, col[0]);
                        col[1] = _mm256_fmadd_ps(a1, bj, col[1]);
                    }
                    (a, b) = (a.add(MR32), b.add(NR));
                }
            }
            let $va = _mm256_set1_ps(alpha);
            for j in 0..2 * NR {
                // SAFETY: caller guarantees 16 read/writable floats at c + col*ldc for col = j/2 < 6.
                unsafe {
                    let ($cj, $acc) = (c.add((j / 2) * ldc + 8 * (j % 2)), acc[j / 2][j % 2]);
                    $out
                }
            }
        }};
    }
    // SAFETY: a prefetch is only a hint, and c + j*ldc, c + j*ldc + 15 lie in the caller's tile (see # Safety).
    for j in 0..NR { unsafe { for o in [0, 15] { _mm_prefetch::<_MM_HINT_T0>(c.add(j * ldc + o) as *const i8) } } }
    if beta == 0.0 { // C may hold NaN: store alpha*acc, never load C.
        tile!(cj, acc, va => _mm256_storeu_ps(cj, _mm256_mul_ps(va, acc)))
    } else {
        if beta != 1.0 {
            let vb = _mm256_set1_ps(beta);
            for j in 0..2 * NR {
                // SAFETY: as in the epilogue.
                unsafe {
                    let cj = c.add((j / 2) * ldc + 8 * (j % 2));
                    _mm256_storeu_ps(cj, _mm256_mul_ps(vb, _mm256_loadu_ps(cj)));
                }
            }
        }
        tile!(cj, acc, va => _mm256_storeu_ps(cj, _mm256_fmadd_ps(va, acc, _mm256_loadu_ps(cj))))
    }
}
