//! Prepared triangular factors and caller-owned right-hand sides, LP64.
use std::{hint::black_box, time::Instant};
#[cfg(rustpeer)] mod rust;
#[cfg(not(any(vendor,rustpeer)))]
use bismuth::{Diag::*, Layout::ColMajor, Side::*, Transpose::*, Uplo::*};

macro_rules! sweep {
    ($ty:ty,$bi:ident,$sm:literal,$sv:literal,$feosm:literal) => {{
        #[cfg(vendor)]
        unsafe extern "C" {
            #[cfg_attr(scipy,link_name=concat!("scipy_",$sm))]
            #[cfg_attr(feo,link_name=$feosm)]
            #[cfg_attr(not(any(scipy,feo)),link_name=$sm)]
            fn sm(side:&u8,uplo:&u8,tr:&u8,diag:&u8,m:&i32,n:&i32,alpha:&$ty,
                  a:*const $ty,lda:&i32,b:*mut $ty,ldb:&i32);
            #[cfg(not(feo))]
            #[cfg_attr(scipy,link_name=concat!("scipy_",$sv))]
            #[cfg_attr(not(scipy),link_name=$sv)]
            fn sv(uplo:&u8,tr:&u8,diag:&u8,n:&i32,a:*const $ty,lda:&i32,x:*mut $ty,inc:&i32);
        }
        let seed: u64 = std::env::args().nth(1).unwrap().parse().unwrap();
        let vector = std::env::args().nth(2).as_deref()==Some("sv");
        let mut state = seed;
        let mut rand = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state>>32) as u32
        };
        let mut cases = vec![(9,1),(16,1),(31,1),(64,1),(127,1),(256,1),(513,1),(1031,1),
                             (63,2),(96,7),(129,16)];
        if seed != 4123 { cases = (0..4).map(|_| (19+rand() as usize%781,1)).collect(); }
        for (idx,(d,r)) in cases.into_iter().enumerate() {
            if vector && r!=1 { continue }
            for f in 0..16 {
                let (left,lower,tr,unit) = (f&1==0,f&2==0,f&4!=0,f&8!=0);
                let (m,n) = if left {(d,r)} else {(r,d)};
                let pad = if (idx+f/2)%2==0 {0} else {5};
                let (lda,ldb) = (d+pad,m+pad);
                let alpha: $ty = if (idx+f/4)%2==0 {1.} else {-0.75};
                let mut sample = || (rand() as f64/2147483648.-1.) as $ty;
                let mut a = vec![<$ty>::NAN; (d-1)*lda+d];
                for j in 0..d {
                    if !unit { a[j*lda+j] = 1.5+0.25*sample(); }
                    for i in if lower {j+1..d} else {0..j} { a[j*lda+i]=sample()/(2*d) as $ty; }
                }
                let mut init = vec![37.; (n-1)*ldb+m];
                for col in init.chunks_mut(ldb) { for x in &mut col[..m] { *x=sample(); } }
                let mut b = init.clone();
                let mut times = [0;10];
                let mut first = None;
                for ns in &mut times {
                    b.copy_from_slice(&init);
                    let t = Instant::now();
                    #[cfg(rustpeer)]
                    rust::$bi(left,lower,tr,unit,m,n,alpha,&a,lda,&mut b,ldb);
                    #[cfg(not(any(vendor,rustpeer)))]
                    bismuth::$bi(ColMajor,if left {Left} else {Right},if lower {Lower} else {Upper},
                        if tr {Trans} else {NoTrans},if unit {Unit} else {NonUnit},m,n,alpha,&a,lda,&mut b,ldb);
                    #[cfg(vendor)]
                    // SAFETY: LP64 BLAS. Positive strides and exact BLAS extents above.
                    // Right solves transpose the equation when using the vector API.
                    unsafe {
                        let u=if lower {b'L'} else {b'U'};
                        let diag=if unit {b'U'} else {b'N'};
                        let op=|x| if x {b'T'} else {b'N'};
                        if vector {
                            #[cfg(not(feo))]
                            {
                                let step=if left {1} else {ldb};
                                if alpha!=1. { for y in b.iter_mut().step_by(step) { *y*=alpha; } }
                                sv(&u,&op(tr^!left),&diag,&(d as i32),a.as_ptr(),&(lda as i32),b.as_mut_ptr(),&(step as i32));
                            }
                        } else {
                            sm(&if left {b'L'} else {b'R'},&u,&op(tr),&diag,&(m as i32),&(n as i32),
                               &alpha,a.as_ptr(),&(lda as i32),b.as_mut_ptr(),&(ldb as i32));
                        }
                    }
                    black_box(&b);
                    *ns = t.elapsed().as_nanos();
                    if let Some(ref prev) = first { assert_eq!(prev,&b); } else { first=Some(b.clone()); }
                }
                let mut error=0f64;
                for j in 0..r {
                    let ix=|i:usize| if left {i+j*ldb} else {j+i*ldb};
                    for i in 0..d {
                        let rhs=init[ix(i)] as f64*alpha as f64;
                        let (mut sum,mut scale)=(0.,rhs.abs());
                        let transpose=tr^!left;
                        for p in if lower^transpose {0..i+1} else {i..d} {
                            let coeff=if unit && i==p {1.} else {a[if transpose {p+i*lda} else {i+p*lda}] as f64};
                            let term=coeff*b[ix(p)] as f64;
                            sum+=term;
                            scale+=term.abs();
                        }
                        let e=(rhs-sum).abs()/scale.max(f64::MIN_POSITIVE);
                        assert!(e.is_finite() && e<=8.*d as f64*<$ty>::EPSILON as f64,"d={d} f={f} error={e}");
                        error=error.max(e);
                    }
                }
                for col in b.chunks(ldb) { assert!(col[m..].iter().all(|&x| x==37.)); }
                let hash=b.iter().fold(0u64,|h,x| h.rotate_left(7)^u64::from(x.to_bits()));
                print!("{},{idx},{d},{r},{f},{pad},{alpha},{error:e},{hash:x}",stringify!($ty));
                for ns in times { print!(",{ns}"); }
                println!();
            }
        }
    }};
}

fn main() {
    sweep!(f64,trsm_f64,"dtrsm_","dtrsv_","blasfeo_blas_dtrsm");
    sweep!(f32,trsm_f32,"strsm_","strsv_","blasfeo_blas_strsm");
}
