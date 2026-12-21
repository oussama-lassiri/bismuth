use core::arch::aarch64::*;

pub(super) fn available() -> bool {
    std::arch::is_aarch64_feature_detected!("neon")
}

macro_rules! kernel {
    (fn $name:ident, $t:ty, $mr:literal, $lanes:literal, $zero:ident, $load:ident, $fma:ident, $store:ident) => {
        /// Safety: NEON, readable k*MR and k*4 panels, and writable MR*4 output.
        #[inline(never)]
        #[target_feature(enable = "neon")]
        pub(super) unsafe fn $name(k: usize, a: *const $t, b: *const $t, out: *mut $t) {
            let mut s = [[$zero(0.); 4]; 4];
            // SAFETY: all unaligned vector accesses are within their packed panel or output tile.
            unsafe {
                for p in 0..k {
                    let v: [_; 4] = core::array::from_fn(|i| $load(a.add(p * $mr + i * $lanes)));
                    for (j, col) in s.iter_mut().enumerate() {
                        let scale = *b.add(p * 4 + j);
                        for (acc, a) in col.iter_mut().zip(v) {
                            *acc = $fma(*acc, a, scale);
                        }
                    }
                }
                for (j, col) in s.into_iter().enumerate() {
                    for (i, acc) in col.into_iter().enumerate() {
                        $store(out.add(j * $mr + i * $lanes), acc);
                    }
                }
            }
        }
    };
}

kernel!(fn bismuth_ukr_f64_8x4, f64, 8, 2, vdupq_n_f64, vld1q_f64, vfmaq_n_f64, vst1q_f64);
kernel!(fn bismuth_ukr_f32_16x4, f32, 16, 4, vdupq_n_f32, vld1q_f32, vfmaq_n_f32, vst1q_f32);
