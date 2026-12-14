"""Experimental fixed-pitch panel kernel in a comparison-only copy."""
from pathlib import Path
import shutil
import sys
dest=Path("hot")
shutil.copytree("../digit/src",dest/"src")
p=dest/"src/complex.rs"
s=p.read_text()
a=s.index('fn meson_fast(')
b=s.index('fn meson_trace(',a)
old='crate::ukr::bismuth_ukr_f64_8x6(kk, pa.as_ptr(), pb.as_ptr(), t.as_mut_ptr(), 8, 1., (k0 > 0) as u8 as f64)'
new='bismuth_ukr_f64_8x6_local(kk, pa.as_ptr(), pb.as_ptr(), t.as_mut_ptr(), k0 > 0)'
assert s[a:b].count(old)==1
s=s[:a]+s[a:b].replace(old,new)+s[b:]
a=s.index('/// Pack one bank at a time')
s=s[:a]+'''/// A short-lived column-major tile is already hot. Avoid issuing hints
/// to the same cache lines on every panel, and keep the depth order.
///
/// # Safety
/// Caller checks AVX2/FMA, packed inputs of 8*k and 6*k doubles
/// and an exclusive output of 48 doubles, initialized if add.
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
unsafe fn bismuth_ukr_f64_8x6_local(k: usize, mut a: *const f64, mut b: *const f64, c: *mut f64, add: bool) {
    use core::arch::x86_64::*;
    let mut acc = [[_mm256_setzero_pd(); 2]; 6];
    macro_rules! step {
        () => {{
            // SAFETY: exactly k invocations in order, reading one depth each.
            unsafe {
                let x = _mm256_loadu_pd(a);
                let y = _mm256_loadu_pd(a.add(4));
                for (j, z) in acc.iter_mut().enumerate() {
                    let v = _mm256_broadcast_sd(&*b.add(j));
                    z[0] = _mm256_fmadd_pd(x, v, z[0]);
                    z[1] = _mm256_fmadd_pd(y, v, z[1]);
                }
                a = a.add(8);
                b = b.add(6);
            }
        }}
    }
    for _ in 0..k/2 { step!(); step!(); }
    for _ in 0..k%2 { step!(); }
    for j in 0..12 {
        let z = &acc[j/2][j%2];
        // SAFETY: j < 12. C is initialized on accumulation only.
        unsafe {
            let d = c.add(j * 4);
            let v = if add { _mm256_add_pd(*z, _mm256_loadu_pd(d)) } else { *z };
            _mm256_storeu_pd(d, v);
        }
    }
}

'''+s[a:]
p.write_text(s)
