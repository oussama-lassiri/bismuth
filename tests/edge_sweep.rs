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
