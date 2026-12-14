#[cfg(not(vendor))]
use bismuth::{Layout::*, Transpose::*, Uplo::*};
use std::{hint::black_box, time::Instant};

macro_rules! sweep {
    ($ty:ty,$bi:ident,$blas:ident) => {{
        #[cfg(vendor)]
        unsafe extern "C" {
            fn $blas(layout:i32, up:i32, tr:i32, n:i32, k:i32, alpha:$ty, a:*const $ty,
                     lda:i32, beta:$ty, c:*mut $ty, ldc:i32);
        }
        let mut seed = 891347u64;
        let mut rand = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as usize
        };
        let suite = std::env::args().nth(1).unwrap();
        let mut shapes = vec![];
        if suite == "edges" {
            for n in [95, 96, 109, 139, 166, 183, 211, 239, 254, 255, 256] {
                let threshold = (1usize << 20).div_ceil(n * n);
                for k in [threshold - 1, threshold, threshold + 1, 384, 385] {
                    shapes.push((n, k, rand() % 8, rand() % 13));
                }
            }
        } else if suite == "random" {
            for _ in 0..40 {
                shapes.push((96 + rand() % 160, 120 + rand() % 265, rand() % 8, rand() % 11));
            }
        } else {
            assert_eq!(suite, "square");
            for n in [64, 96, 103, 112, 127, 128, 129, 152, 176, 191, 192, 223, 255, 256, 373] {
                for flags in [0, 6] {
                    shapes.push((n, n, flags, if flags == 0 { 0 } else { 3 }));
                }
            }
        }
        for (n, k, flags, pad) in shapes {
            let (row, upper, trans) = (flags & 1 != 0, flags & 2 != 0, flags & 4 != 0);
            let lda = if row ^ trans { k } else { n } + pad;
            let ldc = n + pad;
            let mut a = vec![<$ty>::NAN; lda * (if row ^ trans { n } else { k }) - pad];
            let ix = |i: usize, p: usize| if row ^ trans { i * lda + p } else { p * lda + i };
            for p in 0..k {
                for i in 0..n {
                    a[ix(i, p)] = (rand() % 31) as $ty - 15.;
                }
            }
            let mut c = vec![0. as $ty; ldc * n - pad];
            let mut want = vec![-779. as $ty; c.len()];
            let alpha = if flags == 0 { 1. } else { -1.25 };
            for j in 0..n {
                for i in 0..n {
                    if (upper && i <= j) || (!upper && i >= j) {
                        let mut sum = 0i32;
                        for p in 0..k {
                            sum += a[ix(i, p)] as i32 * a[ix(j, p)] as i32;
                        }
                        want[if row { i * ldc + j } else { j * ldc + i }] = alpha * sum as $ty;
                    }
                }
            }
            let mut times = vec![];
            for round in 0..=12 {
                c.fill(-779.);
                let now = Instant::now();
                #[cfg(not(vendor))]
                bismuth::$bi(
                    if row { RowMajor } else { ColMajor },
                    if upper { Upper } else { Lower },
                    if trans { Trans } else { NoTrans },
                    n,
                    k,
                    alpha,
                    &a,
                    lda,
                    0.,
                    black_box(&mut c),
                    ldc,
                );
                #[cfg(vendor)]
                // SAFETY: LP64 CBLAS. The checked small shapes use valid minimal spans and disjoint buffers.
                unsafe {
                    $blas(
                        if row { 101 } else { 102 },
                        if upper { 121 } else { 122 },
                        if trans { 112 } else { 111 },
                        n as i32,
                        k as i32,
                        alpha,
                        a.as_ptr(),
                        lda as i32,
                        0.,
                        black_box(&mut c).as_mut_ptr(),
                        ldc as i32,
                    );
                }
                let ns = now.elapsed().as_nanos();
                assert_eq!(c, want, "bad triangle, {n} {k} {flags}");
                if round > 0 {
                    times.push(ns.to_string())
                }
            }
            println!("{},{n},{k},{flags},{pad},0,{}", stringify!($ty), times.join(","));
        }
    }};
}
fn main() {
    println!("type,n,k,flags,pad,error,ns1,ns2,ns3,ns4,ns5,ns6,ns7,ns8,ns9,ns10,ns11,ns12");
    sweep!(f64, syrk_f64, cblas_dsyrk);
    sweep!(f32, syrk_f32, cblas_ssyrk);
}
