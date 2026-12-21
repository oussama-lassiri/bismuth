use core::arch::x86_64::*;

pub(super) fn available() -> bool {
    std::is_x86_feature_detected!("avx512f")
        && std::env::var_os("BISMUTH_GEMM_BACKEND").is_some_and(|x| x == "avx512")
}

macro_rules! kernel {
    (fn $name:ident, $t:ty, $mr:literal, $zero:ident, $load:ident, $splat:ident, $fma:ident, $store:ident) => {
        /// Safety: AVX-512F, readable k*MR and k*4 panels, and writable MR*4 output.
        #[inline(never)]
        #[target_feature(enable = "avx512f")]
        pub(super) unsafe fn $name(k: usize, a: *const $t, b: *const $t, out: *mut $t) {
            let mut s = [$zero(); 4];
            // SAFETY: all loads/stores are unaligned and bounded by the packed panels and tile.
            unsafe {
                for p in 0..k {
                    let v = $load(a.add(p * $mr));
                    for (j, acc) in s.iter_mut().enumerate() {
                        *acc = $fma(v, $splat(*b.add(p * 4 + j)), *acc);
                    }
                }
                for (j, acc) in s.into_iter().enumerate() {
                    $store(out.add(j * $mr), acc);
                }
            }
        }
    };
}

kernel!(fn bismuth_ukr_f64_8x4, f64, 8, _mm512_setzero_pd, _mm512_loadu_pd,
        _mm512_set1_pd, _mm512_fmadd_pd, _mm512_storeu_pd);
kernel!(fn bismuth_ukr_f32_16x4, f32, 16, _mm512_setzero_ps, _mm512_loadu_ps,
        _mm512_set1_ps, _mm512_fmadd_ps, _mm512_storeu_ps);
