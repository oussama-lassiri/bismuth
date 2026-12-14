//! Stress the shared exact accumulator through a matrix with a known inverse.
use bismuth::{cholesky::potri_f64,Uplo};
use std::time::Instant;

fn main() {
    let n:usize=std::env::args().nth(1).unwrap().parse().unwrap();
    let power:i32=std::env::args().nth(2).unwrap().parse().unwrap();
    let d=|i:usize| 2f64.powi(if i%2==0 {power} else {-power});
    let mut l=vec![0.;n*n];
    for i in 0..n {
        l[i*n+i]=d(i);
        if i>0 { l[(i-1)*n+i]=-0.5*d(i); }
    }
    let mut a=l.clone();
    for pass in 0..6 {
        let start=Instant::now();
        for _ in 0..8 {
            a.copy_from_slice(&l);
            potri_f64(Uplo::Lower,n,std::hint::black_box(&mut a),n).unwrap();
        }
        let us=start.elapsed().as_secs_f64()*125000.;
        let mut worst=0f64;
        for i in 0..n {for j in 0..=i {
            let exact = 0.5f64.powi((i-j) as i32)*(1.-0.25f64.powi((n-i) as i32))/0.75/d(i)/d(j);
            let er=(a[i+j*n]/exact-1.).abs();
            assert!(er<1e-14,"{i} {j} {er}");
            worst=worst.max(er);
        }}
        println!("{n},{power},{pass},{us:.3},{worst:.3e}");
    }
}
