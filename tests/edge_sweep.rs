//! An independent product sweep supplementing the frozen OpenBLAS comparisons.
use bismuth::{
    Layout::{ColMajor, RowMajor},
    Transpose::{NoTrans, Trans},
};

macro_rules! sweep {
    ($name:ident, $ty:ty, $gemm:ident) => {
        #[test]
        fn $name() {
            let mut cases=0;
            for d in [1,2,3,4,7,8,13,15,16,17,31,32,33,63,64,65,127,128,129,255,257,513] {
                for (m,n,k) in [(d,9,13),(11,d,13),(11,9,d)] {
                    for layout in [ColMajor,RowMajor] {
                        for ta in [NoTrans,Trans] {
                            for tb in [NoTrans,Trans] {
                                for padded in [false,true] {
                                    for beta in [0.,1.] {
                                        // Small integers give an exact oracle in both precisions.
                                        let matrix = |r:usize,c:usize,t,pad| {
                                            let rows=(layout==RowMajor)^(t==Trans);
                                            let (minor,major)=if rows {(c,r)}else{(r,c)};
                                            let ld=minor+if padded {pad}else{0};
                                            (vec![<$ty>::NAN; (major-1)*ld+minor],ld,move |i:usize,j:usize| if rows {j+i*ld}else{i+j*ld})
                                        };
                                        let (mut a,lda,ia)=matrix(m,k,ta,7);
                                        let (mut b,ldb,ib)=matrix(k,n,tb,3);
                                        let (mut c,ldc,ic)=matrix(m,n,NoTrans,5);
                                        for i in 0..m {for l in 0..k {a[ia(i,l)]=((i+2*l)%5+1) as $ty;}}
                                        for j in 0..n {for l in 0..k {b[ib(l,j)]=((3*j+l)%7+1) as $ty;}}
                                        c.fill(-7777.);
                                        let mut expected=c.clone();
                                        for i in 0..m {for j in 0..n {
                                            c[ic(i,j)]=if beta==0. {<$ty>::NAN}else{3.};
                                            let sum:usize=(0..k).map(|l| ((i+2*l)%5+1)*((3*j+l)%7+1)).sum();
                                            expected[ic(i,j)]=3.*beta-sum as $ty;
                                        }}
                                        bismuth::$gemm(layout,ta,tb,m,n,k,-1.,&a,lda,&b,ldb,beta,&mut c,ldc);
                                        assert_eq!(c,expected,"{layout:?} {ta:?} {tb:?} {m}x{n}x{k} padded={padded} beta={beta}");
                                        cases+=1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            assert_eq!(cases,22*3*8*2*2);
        }
    };
}
sweep!(edge_products_f64, f64, gemm_f64);
sweep!(edge_products_f32, f32, gemm_f32);

// Exercise the one-worker SYRK path even on a many-core CI host. With
// A(i,p) = u(i) + v(p), AAᵀ has a closed form independent of GEMM.
macro_rules! triangle {
    ($name:ident, $ty:ty, $syrk:ident) => {
        #[test]
        fn $name() {
            use bismuth::Uplo::{Lower, Upper};
            bismuth::with_max_threads(1, || {
                for (n,k) in [(96,114),(127,65),(128,64),(129,64),(177,192),(255,384),(255,385)] {
                    let u = |i: usize| (i % 23) as i32 - 11;
                    let v = |p: usize| ((p*7) % 17) as i32 - 8;
                    let s: i32 = (0..k).map(v).sum();
                    let q: i32 = (0..k).map(|p| v(p)*v(p)).sum();
                    for flag in 0..8 {
                        let (row, up, tr) = (flag&1!=0, flag&2!=0, flag&4!=0);
                        let (minor, major) = if row^tr {(k,n)} else {(n,k)};
                        let (lda,ldc) = (minor+5,n+3);
                        let mut a = vec![<$ty>::NAN; lda*(major-1)+minor];
                        for i in 0..n { for p in 0..k {
                            a[if row^tr {i*lda+p} else {p*lda+i}] = (u(i)+v(p)) as $ty;
                        }}
                        let mut c = vec![137.; ldc*(n-1)+n];
                        let mut want = c.clone();
                        for i in 0..n { for j in 0..n {
                            if (up && i<=j) || (!up && i>=j) {
                                let idx = if row {i*ldc+j} else {j*ldc+i};
                                c[idx] = <$ty>::NAN;
                                let dot = k as i32*u(i)*u(j) + s*(u(i)+u(j)) + q;
                                want[idx] = -1.25 * dot as $ty;
                            }
                        }}
                        bismuth::$syrk(if row {RowMajor} else {ColMajor}, if up {Upper} else {Lower},
                            if tr {Trans} else {NoTrans}, n,k,-1.25,&a,lda,0.,&mut c,ldc);
                        assert_eq!(c, want, "n={n} k={k} flags={flag}");
                    }
                }
            });
        }
    };
}
triangle!(symmetric_edges_f64, f64, syrk_f64);
triangle!(symmetric_edges_f32, f32, syrk_f32);

// A transposed matrix on the right can turn a row product into a GEMV.
// Use minimal extents and poison every input gap and every overwritten entry.
macro_rules! row_product {
    ($name:ident, $ty:ty, $gemm:ident) => {
        #[test]
        fn $name() {
            for (n,k,workers) in [(2,1,1),(127,255,1),(128,384,1),(129,513,1),(1025,1027,3)] {
                bismuth::with_max_threads(workers, || {
                    for (tr,pad,beta) in [(NoTrans,3,0.),(Trans,0,0.5),(Trans,5,0.),(NoTrans,0,-1.)] {
                        let lda = if tr == Trans { k + pad } else { 1 + pad };
                        let step = if tr == Trans { 1 } else { lda };
                        let (ldb,ldc) = (n+7,1+pad);
                        let mut x = vec![<$ty>::NAN; (k-1)*step+1];
                        let mut b = vec![<$ty>::NAN; (k-1)*ldb+n];
                        let mut expected = vec![127.; (n-1)*ldc+1];
                        for p in 0..k {
                            x[p*step] = ((p*17+2)%13) as $ty - 6.;
                            for j in 0..n { b[p*ldb+j] = ((p*3+j*5)%11) as $ty - 5.; }
                        }
                        let mut init = expected.clone();
                        for j in 0..n {
                            init[j*ldc] = if beta == 0. { <$ty>::NAN } else { -2. };
                            let dot: $ty = (0..k).map(|p| x[p*step]*b[p*ldb+j]).sum();
                            expected[j*ldc] = -1.25*dot - 2.*beta;
                        }
                        let mut c = init.clone();
                        bismuth::$gemm(ColMajor,tr,Trans,1,n,k,-1.25,&x,lda,&b,ldb,beta,&mut c,ldc);
                        assert_eq!(c, expected);
                        bismuth::$gemm(RowMajor,Trans,tr,n,1,k,-1.25,&b,ldb,&x,lda,beta,&mut init,ldc);
                        assert_eq!(init, expected);
                    }
                });
            }
        }
    };
}
row_product!(row_product_f32, f32, gemm_f32);
row_product!(row_product_f64, f64, gemm_f64);

// Aᵀ x and xᵀ A share the ordered-dot kernel. Exercise the last partial group,
// K partition boundaries, minimum legal extents and untouched output padding.
macro_rules! dot_products {
    ($name:ident, $ty:ty, $gemm:ident) => {
        #[test]
        fn $name() {
            for n in [3,4,5,6,7,8,17] {
                for k in [1,383,384,385,511,512,513,1031] {
                    let ld = k + 5;
                    let mut a = vec![<$ty>::NAN; (n-1)*ld+k];
                    for j in 0..n { for p in 0..k {
                        a[j*ld+p] = ((3*j+7*p)%13) as $ty - 6.;
                    }}
                    for inc in [1,7] {
                        let mut x = vec![<$ty>::NAN; (k-1)*inc+1];
                        for p in 0..k { x[p*inc] = (p%5) as $ty - 2.; }
                        let (tx,ldx) = if inc == 1 { (NoTrans,k) } else { (Trans,inc) };
                        for beta in [0.,-0.5] {
                            let old = if beta == 0. { <$ty>::NAN } else { 3. };
                            let mut want = vec![91.; (n-1)*5+1];
                            let mut row = want.clone();
                            let mut col = vec![old; n];
                            for j in 0..n {
                                let dot: $ty = (0..k).map(|p| a[j*ld+p]*x[p*inc]).sum();
                                want[j*5] = 1.25*dot + 3.*beta;
                                row[j*5] = old;
                            }
                            let mut other = row.clone();
                            bismuth::$gemm(ColMajor,Trans,tx,n,1,k,1.25,&a,ld,&x,ldx,beta,&mut col,n);
                            let row_tx = if inc == 1 { Trans } else { NoTrans };
                            bismuth::$gemm(ColMajor,row_tx,NoTrans,1,n,k,1.25,&x,ldx,&a,ld,beta,&mut row,5);
                            bismuth::$gemm(RowMajor,NoTrans,row_tx,n,1,k,1.25,&a,ld,&x,ldx,beta,&mut other,5);
                            assert_eq!(row,want);
                            assert_eq!(other,want);
                            assert!(col.iter().copied().eq(want.iter().step_by(5).copied()));
                        }
                    }
                }
            }
        }
    };
}
dot_products!(ordered_dots_f32, f32, gemm_f32);
dot_products!(ordered_dots_f64, f64, gemm_f64);
