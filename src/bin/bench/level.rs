//! Both libraries see the same inputs. TRSM includes the same RHS reset in both times.
use super::*;
use bismuth::{CTranspose::NoTrans as N, Diag::NonUnit, Side::Left, Uplo::Lower};

type Cgemm<T> = unsafe extern "C" fn(i32, i32, i32, i32, i32, i32, *const [T;2], *const [T;2], i32,
                                    *const [T;2], i32, *const [T;2], *mut [T;2], i32);
type Trsm<T> = unsafe extern "C" fn(i32, i32, i32, i32, i32, i32, i32, T, *const T, i32, *mut T, i32);
type Syrk<T> = unsafe extern "C" fn(i32, i32, i32, i32, i32, T, *const T, i32, T, *mut T, i32);

pub(super) fn rows(cat: &str, th: &str) {
    if th.starts_with("8 ") { return }
    for &n in if cat == "complex" { &[512, 1024, 2048] } else { &[1024, 2048, 4096] } {
        let lib = Lib::blas();
        // SAFETY: exact LP64 CBLAS signatures for complex GEMM, real TRSM and SYRK, typed per precision.
        unsafe {
            cases(cat, th, n, "f64", |x| x, lib.sym("cblas_zgemm"), lib.sym("cblas_dtrsm"), lib.sym("cblas_dsyrk"),
                bismuth::zgemm, bismuth::trsm_f64, bismuth::syrk_f64);
            cases(cat, th, n, "f32", |x| x as f32, lib.sym("cblas_cgemm"), lib.sym("cblas_strsm"), lib.sym("cblas_ssyrk"),
                bismuth::cgemm, bismuth::trsm_f32, bismuth::syrk_f32);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cases<T: Copy + From<f32> + Into<f64>>(cat: &str, th: &str, n: usize, ty: &str, cast: fn(f64) -> T,
    cg: Cgemm<T>, tr: Trsm<T>, sy: Syrk<T>,
    g: fn(bismuth::Layout, bismuth::CTranspose, bismuth::CTranspose, usize, usize, usize, [T;2], &[[T;2]], usize,
          &[[T;2]], usize, [T;2], &mut [[T;2]], usize),
    t: fn(bismuth::Layout, bismuth::Side, bismuth::Uplo, bismuth::Transpose, bismuth::Diag, usize, usize, T, &[T], usize, &mut [T], usize),
    s: fn(bismuth::Layout, bismuth::Uplo, bismuth::Transpose, usize, usize, T, &[T], usize, T, &mut [T], usize)) {
    let (d, first, zero, one) = (n as i32, ty == "f64", cast(0.), cast(1.));
    let tol = (if first { 1e-12 } else { 1e-4 }) * (n as f64).sqrt();
    let shape = format!("{n}x{n}");
    let draw = |len, seed| rand(len, seed).into_iter().map(cast).collect::<Vec<_>>();
    match cat {
        "complex" => {
            let (a, b) = (draw(2*n*n, 731), draw(2*n*n, 193));
            let (a, b) = (a.as_chunks::<2>().0, b.as_chunks::<2>().0);
            let (alpha, beta) = ([one, zero], [zero, zero]);
            // SAFETY: contiguous interleaved pairs in three n by n matrices, scalars and operands live through cg.
            row::<T>(cat, &shape, ty, th, 2*n*n, tol, first, |c| unsafe {
                cg(102,111,111,d,d,d,&alpha,a.as_ptr(),d,b.as_ptr(),d,&beta,c.as_mut_ptr().cast(),d)
            }, |c| g(ColMajor,N,N,n,n,n,alpha,a,n,b,n,beta,c.as_chunks_mut::<2>().0,n));
        }
        "trsm" => {
            let mut a = draw(n*n, 118);
            let b = draw(n*n, 3);
            for j in 0..n { for i in j..n {
                a[i+j*n] = if i == j { one } else { cast(a[i+j*n].into() / n as f64) };
            } }
            row::<T>(cat, &shape, ty, th, n*n, tol, first, |c| {
                c.copy_from_slice(&b);
                // SAFETY: left lower, non-unit diagonal and full n by n RHS, both ld=n.
                unsafe { tr(102,141,122,111,131,d,d,one,a.as_ptr(),d,c.as_mut_ptr(),d) }
            }, |c| { c.copy_from_slice(&b); t(ColMajor,Left,Lower,NoTrans,NonUnit,n,n,one,&a,n,c,n) });
        }
        "syrk" => {
            let a = draw(n*n, 253);
            // SAFETY: NoTrans, n=k=d, A and C both have n*n entries with ld=n.
            row::<T>(cat, &shape, ty, th, n*n, tol, first, |c| unsafe {
                sy(102,122,111,d,d,one,a.as_ptr(),d,zero,c.as_mut_ptr(),d)
            }, |c| s(ColMajor,Lower,NoTrans,n,n,one,&a,n,zero,c,n));
        }
        _ => unreachable!(),
    }
}
