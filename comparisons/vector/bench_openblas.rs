#[cfg(not(vendor))]
use bismuth::{Layout::*, Transpose::*};
use std::{hint::black_box, time::Instant};

macro_rules! sweep {
    ($ty:ty,$bi:ident,$standard:literal,$feo:literal) => {{
        #[cfg(vendor)]
        unsafe extern "C" {
            #[cfg_attr(blasfeo, link_name=$feo)]
            #[cfg_attr(scipy, link_name=concat!("scipy_", $standard))]
            #[cfg_attr(not(any(blasfeo,scipy)), link_name=$standard)]
            fn mul(ta:*const u8,tb:*const u8,m:&i32,n:&i32,k:&i32,alpha:&$ty,a:*const $ty,
                   lda:&i32,b:*const $ty,ldb:&i32,beta:&$ty,c:*mut $ty,ldc:&i32);
        }
        let mut seed: u64 = std::env::args().nth(1).unwrap().parse().unwrap();
        let mut rand = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as usize
        };
        let mut shapes = vec![(3,1),(8,7),(17,31),(47,5),(53,202),(127,255),(128,384),
                              (129,385),(257,513),(511,129),(1024,1001),(2048,1025)];
        for _ in 0..5 { shapes.push((rand()%1531+2,rand()%801+1)); }
        for (index,(len,depth)) in shapes.into_iter().enumerate() {
            for mode in 0..6 {
                let (m,n,k,ta,tb) = match mode {
                    4 => (len,1,depth,false,index%2==0),
                    5 if index<3 => (len,len,depth,false,true),
                    5 => (1,len,depth,index%2==0,false),
                    _ => (1,len,depth,mode&1!=0,true),
                };
                let pad = if mode&2!=0 || (mode>=4 && index%2!=0) { 5 } else { 0 };
                let exact = index<12;
                let mut data = |r:usize,s:usize| {
                    let ld = r+pad;
                    let values: Vec<$ty> = (0..ld*(s-1)+r).map(|_| {
                        if exact { ((rand()%31) as $ty-15.)/16. }
                        else { (rand() as $ty/2147483648.)-1. }
                    }).collect();
                    (values,ld)
                };
                let (a,lda) = if ta {data(k,m)} else {data(m,k)};
                let (b,ldb) = if tb {data(n,k)} else {data(k,n)};
                let (init,ldc) = data(m,n);
                let (alpha,beta): ($ty,$ty) = if (index+mode)%2==0 {(1.,0.)}
                    else if exact {(-1.25,0.5)} else {(-0.763,0.34)};
                let mut want: Vec<_> = init.iter().map(|&x| (x as f64,0.)).collect();
                for j in 0..n { for i in 0..m {
                    let (mut sum,mut scale) = (0.,0.);
                    for p in 0..k {
                        let x = a[if ta {p+i*lda} else {i+p*lda}] as f64
                              * b[if tb {j+p*ldb} else {p+j*ldb}] as f64;
                        sum += x;
                        scale += x.abs();
                    }
                    let old = beta as f64*init[i+j*ldc] as f64;
                    let tol = if exact {0.} else {
                        (k+3) as f64 * <$ty>::EPSILON as f64 * (scale*(alpha as f64).abs()+old.abs())
                    };
                    want[i+j*ldc] = (sum*alpha as f64 + old,tol);
                }}
                let mut c = init.clone();
                let mut err = 0f64;
                let mut times = [0;10];
                for ns in &mut times {
                    c.copy_from_slice(&init);
                    let t = Instant::now();
                    #[cfg(vendor)]
                    // SAFETY: LP64 BLAS, validated small dimensions and minimal legal extents above.
                    unsafe {
                        mul(if ta {b"T"} else {b"N"}.as_ptr(),if tb {b"T"} else {b"N"}.as_ptr(),
                            &(m as i32),&(n as i32),&(k as i32),&alpha,a.as_ptr(),&(lda as i32),
                            b.as_ptr(),&(ldb as i32),&beta,c.as_mut_ptr(),&(ldc as i32));
                    }
                    #[cfg(not(vendor))]
                    bismuth::$bi(ColMajor,if ta {Trans} else {NoTrans},if tb {Trans} else {NoTrans},
                        m,n,k,alpha,&a,lda,&b,ldb,beta,&mut c,ldc);
                    black_box(&c);
                    *ns = t.elapsed().as_nanos();
                    for (&got,&(refval,tol)) in c.iter().zip(&want) {
                        let diff = (got as f64-refval).abs();
                        assert!(diff<=tol,"{index}/{mode} {got} vs {refval} tol={tol}");
                        err = err.max(diff);
                    }
                }
                let hash = c.iter().fold(0u64,|h,x| h.rotate_left(7) ^ u64::from(x.to_bits()));
                print!("{},{index},{mode},{m},{n},{k},{ta},{tb},{pad},{alpha},{beta},{err:e},{hash:x}",stringify!($ty));
                for ns in times { print!(",{ns}"); }
                println!();
            }
        }
    }};
}

fn main() {
    sweep!(f64,gemm_f64,"dgemm_","blasfeo_blas_dgemm");
    sweep!(f32,gemm_f32,"sgemm_","blasfeo_blas_sgemm");
}
