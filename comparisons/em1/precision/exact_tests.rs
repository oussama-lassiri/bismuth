//! rustc --edition 2021 -O --test --extern bismuth=.../libbismuth.rlib exact_tests.rs
mod compensated;
use bismuth::complex::MesonOp::{self,*};
type I = [i128;2];
type Z = [f64;2];
fn integer(z: Z) -> I { z.map(|v| v as i128) }
fn mac(z: &mut I, [x,y]: I, [u,v]: I) {
    z[0] += x*u-y*v;
    z[1] += x*v+y*u;
}

// Construct a conventional dense, row-major operator and multiply in i128.
// Each input component fits in 24 bits. At n <= 38, the projected components
// are below 2^55, and the total trace magnitude per component is below 2^123.
fn project(n: usize, op: MesonOp, m: &[Z]) -> Vec<I> {
    let h = n/2;
    let mut a = vec![[0,0];n*n];
    match op {
        Diagonal(d) => for i in 0..n { a[i*n+i][0] = d[i] as i128; },
        Paired(mat) | Cross(mat) => for i in 0..h { for j in 0..h {
            let v = integer(mat[i+j*h]);
            if matches!(op,Paired(_)) {
                a[i*n+j]=v;
                a[(i+h)*n+j+h]=v;
            } else {
                a[i*n+j+h]=v;
                a[(i+h)*n+j]=v.map(|x| -x);
            }
        } }
    }
    let mut y = vec![[0,0];n*n];
    for i in 0..n { for k in 0..n { for j in 0..n {
        mac(&mut y[i*n+j],a[i*n+k],integer(m[k+n*j]));
    } } }
    y
}

#[test]
fn integer_dense_oracle() {
    let mut state = 0xb94f_f8ae_fe23_0588u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((state as i64)>>40) as f64
    };
    for n in [2,6,16,18,32,34,38] {
        let d: Vec<_> = (0..n).map(|_| next()).collect();
        let mut mat = |len| (0..len).map(|_| [next(),next()]).collect::<Vec<_>>();
        let (a,b,f,r) = (mat(n*n/4),mat(n*n/4),mat(n*n),mat(n*n));
        let p: Vec<_> = a.iter().map(|&[x,y]| [-y,x]).collect();
        let q: Vec<_> = a.iter().map(|&[x,y]| [y,-x]).collect();
        let sink = [Cross(&p), Paired(&a), Diagonal(&d), Cross(&b), Cross(&q)];
        let source = [Diagonal(&d), Paired(&a), Cross(&q), Cross(&p)];
        let mut result = [[f64::NAN;2];20];
        compensated::table(n,&sink,&source,&f,&r,&mut result);
        for (j,&s) in source.iter().enumerate() {
            let v = project(n,s,&r);
            for (i,&t) in sink.iter().enumerate() {
                let u = project(n,t,&f);
                let mut z = [0;2];
                for row in 0..n { for col in 0..n {
                    mac(&mut z,u[row*n+col],v[col*n+row]);
                } }
                assert_eq!(result[i+sink.len()*j],z.map(|x| (-x) as f64));
            }
        }
    }
}

#[test]
fn residual_survives_projection_and_final_trace() {
    // At 2^54 a plain binary64 projection loses the added unit completely.
    let a = [[1.,0.],[1.,0.],[1.,0.],[0.,0.]];
    let mut f = [[0.;2];16];
    f[0] = [2f64.powi(54), -2f64.powi(54)];
    f[1] = [1.,2.];
    let mut r = [[0.;2];16];
    r[0] = [1.,0.];
    r[4] = [-1.,0.];
    let mut out = [[0.;2]];
    compensated::table(4,&[Paired(&a)],&[Diagonal(&[1.;4])],&f,&r,&mut out);
    assert_eq!(out,[[-1.,-2.]]);
}
