//! Independent callers share the pool and packing buffers. Products are exact small integers.
use bismuth::{gemm_f32, gemm_f64, Layout::ColMajor, Transpose::{self, NoTrans, Trans}};
use std::{ops::{Add,Mul}, sync::Barrier};
type Gemm<T> = fn(bismuth::Layout,Transpose,Transpose,usize,usize,usize,T,&[T],usize,&[T],usize,T,&mut [T],usize);
fn check<T>(rank: usize, gate: &Barrier, dims: (usize,usize,usize), nan: T, f: Gemm<T>)
where T: Copy + From<i8> + std::fmt::Debug + PartialEq + Add<Output=T> + Mul<Output=T> {
    let (m,n,k) = dims;
    // Avoid a short repeating pattern that can hide an indexing error.
    // Even 999 products of 7^4 and the final factor of two are exact in f32.
    let v = |i: usize| T::from(2*((i as u32).wrapping_mul(0x9e37_79b9)>>29) as i8-7);
    let (ta,tb) = (rank%2==0,rank%4<2);
    let (lda,ldb,ldc) = (if ta { k } else { m }+3, if tb { n } else { k }+5, m+7);
    let mut a = vec![nan; if ta { (m-1)*lda+k } else { (k-1)*lda+m }];
    let mut b = vec![nan; if tb { (k-1)*ldb+n } else { (n-1)*ldb+k }];
    let mut c = vec![v(5); (n-1)*ldc+m];
    let beta = if rank < 4 { T::from(0) } else { T::from(-1) };
    let mut dot = T::from(0);
    for p in 0..k {
        for i in 0..m { a[if ta {p+i*lda} else {i+p*lda}] = v(i+rank)*v(p); }
        for j in 0..n { b[if tb {j+p*ldb} else {p+j*ldb}] = v(p+1)*v(j+rank); }
        dot = dot + v(p)*v(p+1);
    }
    if rank<4 { for col in c.chunks_mut(ldc) { col[..m].fill(nan) } }
    let tr = |t| if t { Trans } else { NoTrans };
    gate.wait();
    f(ColMajor,tr(ta),tr(tb),m,n,k,T::from(-2),&a,lda,&b,ldb,beta,&mut c,ldc);
    for (j,col) in c.chunks(ldc).enumerate() {
        for i in 0..m { assert_eq!(col[i],T::from(-2)*v(i+rank)*dot*v(j+rank)+beta*v(5)); }
        assert!(col[m..].iter().all(|&x| x == v(5)));
    }
}
#[test]
fn independent_callers() {
    for dims in [
        (256,256,256),(199,177,519),(289,277,319),(259,269,999),
        // Two callers use NN (beta zero and minus one) alongside every other
        // transpose. Cover a short split dot, uneven narrow strips and a
        // medium product with short final row and column tiles.
        (544,504,97),(1040,20,785),(147,173,153),
    ] {
        for double in [false,true] {
            let gate = &Barrier::new(8);
            std::thread::scope(|s| {
                for rank in 0..8 { s.spawn(move || {
                    if double { check(rank,gate,dims,f64::NAN,gemm_f64) }
                    else { check(rank,gate,dims,f32::NAN,gemm_f32) }
                }); }
            });
        }
    }
}
