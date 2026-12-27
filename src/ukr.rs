//! Register-blocked AVX2+FMA micro-kernels (SPEC.md section 6). Packed panels in, one MR x NR tile out.

use core::arch::x86_64::*;

pub const MR: usize = 8;
pub const NR: usize = 6;
pub const MR32: usize = 16;

/// C[0..8, 0..6] = alpha * (A_panel x B_panel) + beta * C
/// # Safety
/// CPU has AVX2+FMA; `a` is readable for `8*k` doubles ((i, p) at `a[8*p + i]`), `b` for `6*k` ((p, j) at `b[6*p + j]`);
/// `c + j*ldc .. c + j*ldc + 8` is readable and writable for every j in 0..6. With `beta == 0.0`, C is never read.
/// `b` is aligned for `f64`, since its elements are broadcast through a reference (`&*b.add(j)`); A and C may lie anywhere.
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
/// `b` is aligned for `f32`, since its elements are broadcast through a reference (`&*b.add(j)`); A and C may lie anywhere.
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

// Direct (zero-pack) NN kernels: A, B and C read in place, column-major. 8 accumulators, 2 A loads, 4 broadcasts
// and 8 FMAs per k-step; 13 ymm live, so alpha and beta stay in registers and one k-loop serves every beta.
macro_rules! direct {
    ($(#[$m:meta])* fn $name:ident, $t:ty, $h:expr, $zero:ident, $set1:ident, $loadu:ident, $storeu:ident,
     $bcast:ident, $fmadd:ident, $mul:ident) => {
        $(#[$m])*
        /// # Safety
        /// CPU has AVX2+FMA; `a + p*lda .. a + p*lda + 2*H` (H = 4 for f64, 8 for f32) is readable for every p < k;
        /// `b + j*ldb .. b + j*ldb + k` is readable for every j < 4; `c + j*ldc .. c + j*ldc + 2*H` is readable and
        /// writable for every j < 4. With `beta == 0.0`, C is never read. With `PF`, each k-step also prefetches the
        /// line at `a + p*lda + 2*H` (the next row strip; a prefetch never faults, so it need not be readable).
        /// `b` is aligned for the element type, since its elements are read through references.
        #[inline(never)]
        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn $name<const PF: bool>(k: usize, a: *const $t, lda: usize, b: *const $t, ldb: usize,
                                            c: *mut $t, ldc: usize, alpha: $t, beta: $t) {
            let mut acc = [[$zero(); 2]; 4]; // acc[j][h]: rows h*H..h*H+H of column j
            // wrapping_add: column bases past the caller's B are never dereferenced (k == 0 reads nothing).
            let bc = [b, b.wrapping_add(ldb), b.wrapping_add(ldb.wrapping_mul(2)), b.wrapping_add(ldb.wrapping_mul(3))];
            for p in 0..k { // PF is a constant: each instantiation has one loop, with or without the prefetch
                // SAFETY: p < k, so a + p*lda + 0..2H and bc[j] + p (j < 4) lie in the caller's A and B (see # Safety);
                // indexing by p never forms a pointer past the last column of A, which may end at lda*(k-1) + 2H.
                // The prefetch address is formed with wrapping_add and never dereferenced.
                unsafe {
                    let ap = a.add(p * lda);
                    let (a0, a1) = ($loadu(ap), $loadu(ap.add($h)));
                    if PF { _mm_prefetch::<_MM_HINT_T0>(ap.wrapping_add(2 * $h) as *const i8) }
                    for (j, col) in acc.iter_mut().enumerate() {
                        let bj = $bcast(&*bc[j].add(p));
                        col[0] = $fmadd(a0, bj, col[0]);
                        col[1] = $fmadd(a1, bj, col[1]);
                    }
                }
            }
            let va = $set1(alpha);
            if beta == 0.0 { // C may hold NaN: store alpha*acc, never load C.
                for j in 0..8 {
                    // SAFETY: c + (j/2)*ldc + (j%2)*H .. +H lies in the caller's C tile (column j/2 < 4).
                    unsafe { $storeu(c.add((j / 2) * ldc + (j % 2) * $h), $mul(va, acc[j / 2][j % 2])) }
                }
            } else {
                let vb = $set1(beta);
                for j in 0..8 {
                    // SAFETY: as above; the tile is also readable.
                    unsafe {
                        let cj = c.add((j / 2) * ldc + (j % 2) * $h);
                        $storeu(cj, $fmadd(vb, $loadu(cj), $mul(va, acc[j / 2][j % 2])));
                    }
                }
            }
        }
    };
}

direct!(
    /// Direct NN kernel: C[0..8, 0..4] = alpha * A[0..8, 0..k] * B[0..k, 0..4] + beta * C, all column-major,
    /// read in place: A(i, p) = a[i + p*lda], B(p, j) = b[p + j*ldb], C(i, j) = c[i + j*ldc].
    fn bismuth_ukr_f64_8x4_direct, f64, 4, _mm256_setzero_pd, _mm256_set1_pd, _mm256_loadu_pd, _mm256_storeu_pd,
    _mm256_broadcast_sd, _mm256_fmadd_pd, _mm256_mul_pd);
direct!(
    /// Same for f32 with a 16x4 tile: A(i, p) = a[i + p*lda] for i in 0..16.
    fn bismuth_ukr_f32_16x4_direct, f32, 8, _mm256_setzero_ps, _mm256_set1_ps, _mm256_loadu_ps, _mm256_storeu_ps,
    _mm256_broadcast_ss, _mm256_fmadd_ps, _mm256_mul_ps);

// Direct NN kernels, 6 columns: 12 accumulators, 2 A, broadcasts take up to 16 ymm, so beta is applied before the
// k-loop (expanded once per beta case, as in the packed 8x6 kernel) and alpha rides the loop in a GPR.
macro_rules! direct6 {
    ($(#[$m:meta])* fn $name:ident, $t:ty, $h:expr, $zero:ident, $set1:ident, $loadu:ident, $storeu:ident,
     $bcast:ident, $fmadd:ident, $mul:ident) => {
        $(#[$m])*
        /// # Safety
        /// As for the 4-column direct kernels without `PF`, for every column j < 6 instead of j < 4, `b` aligned as there.
        #[inline(never)]
        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn $name(k: usize, a: *const $t, lda: usize, b: *const $t, ldb: usize, c: *mut $t, ldc: usize,
                            alpha: $t, beta: $t) {
            // wrapping_add: column bases past the caller's B are never dereferenced (k == 0 reads nothing).
            let bc: [*const $t; 6] = core::array::from_fn(|j| b.wrapping_add(j.wrapping_mul(ldb)));
            macro_rules! kloop { () => {{
                let mut acc = [[$zero(); 2]; 6]; // acc[j][h]: rows h*H..h*H+H of column j
                for p in 0..k {
                    // SAFETY: p < k, so a + p*lda + 0..2H and bc[j] + p (j < 6) lie in the caller's A and B (# Safety).
                    unsafe {
                        let ap = a.add(p * lda);
                        let (a0, a1) = ($loadu(ap), $loadu(ap.add($h)));
                        for (j, col) in acc.iter_mut().enumerate() {
                            let bj = $bcast(&*bc[j].add(p));
                            col[0] = $fmadd(a0, bj, col[0]);
                            col[1] = $fmadd(a1, bj, col[1]);
                        }
                    }
                }
                acc
            }} }
            let mut ab = alpha.to_bits(); // asm!, not intrinsics: LLVM folds a vmovq round trip and alpha spills
            // SAFETY: an empty asm that only claims to rewrite one GPR; it touches no memory, stack or flags.
            unsafe { core::arch::asm!("/* {0:r} */", inout(reg) ab, options(nomem, nostack, preserves_flags)) }
            let cj = |j: usize| c.wrapping_add((j / 2) * ldc + (j % 2) * $h); // rows (j%2)*H.. of column j/2 < 6
            if beta == 0.0 { // C may hold NaN: store alpha*acc, never load C.
                let (acc, va) = (kloop!(), $set1(<$t>::from_bits(ab)));
                // SAFETY: cj(j) .. cj(j) + H lies in the caller's writable C tile (# Safety).
                for j in 0..12 { unsafe { $storeu(cj(j), $mul(va, acc[j / 2][j % 2])) } }
            } else {
                if beta != 1.0 {
                    let vb = $set1(beta);
                    // SAFETY: cj(j) .. cj(j) + H lies in the caller's readable and writable C tile (# Safety).
                    for j in 0..12 { unsafe { $storeu(cj(j), $mul(vb, $loadu(cj(j)))) } }
                }
                let (acc, va) = (kloop!(), $set1(<$t>::from_bits(ab)));
                // SAFETY: as for the beta scaling.
                for j in 0..12 { unsafe { $storeu(cj(j), $fmadd(va, acc[j / 2][j % 2], $loadu(cj(j)))) } }
            }
        }
    };
}
direct6!(/// Direct NN kernel: C[0..8, 0..6] = alpha * A[0..8, 0..k] * B[0..k, 0..6] + beta * C, column-major, in place.
    fn bismuth_ukr_f64_8x6_direct, f64, 4, _mm256_setzero_pd, _mm256_set1_pd, _mm256_loadu_pd, _mm256_storeu_pd,
    _mm256_broadcast_sd, _mm256_fmadd_pd, _mm256_mul_pd);
direct6!(/// Same for f32 with a 16x6 tile.
    fn bismuth_ukr_f32_16x6_direct, f32, 8, _mm256_setzero_ps, _mm256_set1_ps, _mm256_loadu_ps, _mm256_storeu_ps,
    _mm256_broadcast_ss, _mm256_fmadd_ps, _mm256_mul_ps);

// Half-height (MR/2 x 6) and half-width (MR x 3) packed tail kernels: read the existing MR/NR packed panels
// (zero packing changes), <= 11 ymm live (0 spills), exact fused epilogue matching the full 8x6/16x6 kernels.
macro_rules! packed_tail {
    (fn $fn_m:ident, fn $fn_n:ident, $t:ty, $mr:expr, $h:expr, $zero:ident, $set1:ident, $loadu:ident, $storeu:ident, $bcast:ident, $fmadd:ident, $mul:ident) => {
        /// # Safety: AVX2+FMA; `a` has `MR*k`, `b` has `6*k` and is element-aligned, `c` has `H` rows x 6 cols at stride `ldc` (`beta==0`: C not read).
        #[inline(never)] #[target_feature(enable = "avx2,fma")]
        pub unsafe fn $fn_m(k: usize, a: *const $t, b: *const $t, c: *mut $t, ldc: usize, alpha: $t, beta: $t) {
            let (mut acc, mut ap, mut bp) = ([$zero(); 6], a, b);
            for _ in 0..k { unsafe { // SAFETY: caller guarantees MR*k at a and 6*k at b.
                let a0 = $loadu(ap);
                for (j, col) in acc.iter_mut().enumerate() { *col = $fmadd(a0, $bcast(&*bp.add(j)), *col); }
                (ap, bp) = (ap.add($mr), bp.add(NR));
            } }
            let (va, vb) = ($set1(alpha), $set1(beta));
            for j in 0..6 { unsafe { // SAFETY: c + j*ldc .. +H is valid per # Safety.
                let cj = c.add(j * ldc);
                let out = if beta == 0.0 { $mul(va, acc[j]) } else { $fmadd(va, acc[j], if beta == 1.0 { $loadu(cj) } else { $mul(vb, $loadu(cj)) }) };
                $storeu(cj, out);
            } }
        }
        /// # Safety: AVX2+FMA; `a` has `MR*k`, `b` has `6*k` and is element-aligned, `c` has `MR` rows x 3 cols at stride `ldc` (`beta==0`: C not read).
        #[inline(never)] #[target_feature(enable = "avx2,fma")]
        pub unsafe fn $fn_n(k: usize, a: *const $t, b: *const $t, c: *mut $t, ldc: usize, alpha: $t, beta: $t) {
            let (mut acc, mut ap, mut bp) = ([[$zero(); 2]; 3], a, b);
            for _ in 0..k { unsafe { // SAFETY: caller guarantees MR*k at a and 6*k at b.
                let (a0, a1) = ($loadu(ap), $loadu(ap.add($h)));
                for (j, col) in acc.iter_mut().enumerate() {
                    let bj = $bcast(&*bp.add(j));
                    col[0] = $fmadd(a0, bj, col[0]); col[1] = $fmadd(a1, bj, col[1]);
                }
                (ap, bp) = (ap.add($mr), bp.add(NR));
            } }
            let (va, vb) = ($set1(alpha), $set1(beta));
            for j in 0..6 { unsafe { // SAFETY: c + (j/2)*ldc + (j%2)*H .. +H is valid per # Safety (j/2 < 3).
                let cj = c.add((j / 2) * ldc + (j % 2) * $h);
                let out = if beta == 0.0 { $mul(va, acc[j / 2][j % 2]) } else { $fmadd(va, acc[j / 2][j % 2], if beta == 1.0 { $loadu(cj) } else { $mul(vb, $loadu(cj)) }) };
                $storeu(cj, out);
            } }
        }
    };
}
packed_tail!(fn bismuth_ukr_f64_4x6, fn bismuth_ukr_f64_8x3, f64, MR, 4, _mm256_setzero_pd, _mm256_set1_pd, _mm256_loadu_pd, _mm256_storeu_pd, _mm256_broadcast_sd, _mm256_fmadd_pd, _mm256_mul_pd);
packed_tail!(fn bismuth_ukr_f32_8x6, fn bismuth_ukr_f32_16x3, f32, MR32, 8, _mm256_setzero_ps, _mm256_set1_ps, _mm256_loadu_ps, _mm256_storeu_ps, _mm256_broadcast_ss, _mm256_fmadd_ps, _mm256_mul_ps);

/// Interleaved complex rank-one update, two rows per register. Keep
/// multiplication, addition and subtraction separate, as in scalar LU.
/// # Safety
/// Caller has detected AVX2 and FMA.
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn bismuth_ukr_c64_2x1_sub(x: &mut [[f64;2]], l: &[[f64;2]], f: [f64;2]) {
    let (a,b) = (_mm256_set1_pd(f[0]), _mm256_set1_pd(f[1]));
    for (x,l) in x.as_chunks_mut::<2>().0.iter_mut().zip(l.as_chunks::<2>().0) {
        // SAFETY: Each disjoint chunk contains exactly four initialized doubles.
        unsafe {
            let v = _mm256_loadu_pd(l.as_ptr().cast());
            let p = _mm256_addsub_pd(_mm256_mul_pd(v,a), _mm256_mul_pd(_mm256_permute_pd::<5>(v),b));
            let c = _mm256_loadu_pd(x.as_ptr().cast());
            _mm256_storeu_pd(x.as_mut_ptr().cast(), _mm256_sub_pd(c,p));
        }
    }
}
