//! Isolated consumers of the pinned, sequential Rust libraries.
macro_rules! adapter {
    ($name:ident,$ty:ty) => {
        #[allow(clippy::too_many_arguments)]
        pub fn $name(left:bool, lower:bool, tr:bool, unit:bool, m:usize, n:usize,
                     alpha:$ty, a:&[$ty], lda:usize, b:&mut [$ty], ldb:usize) {
            let d=if left {m} else {n};
            if alpha!=1. {
                for col in b.chunks_mut(ldb) { for x in &mut col[..m] { *x*=alpha; } }
            }
            #[cfg(oxi)]
            {
                use oxiblas_blas::level3::trsm::{trsm_in_place,Side,Uplo,Trans,Diag};
                use oxiblas_matrix::{MatRef,MatMut};
                let a=MatRef::from_strided(a,d,d,lda,1).unwrap();
                let b=MatMut::from_strided(b,m,n,ldb).unwrap();
                trsm_in_place(if left {Side::Left} else {Side::Right},
                    if lower {Uplo::Lower} else {Uplo::Upper},
                    if tr {Trans::Trans} else {Trans::NoTrans},
                    if unit {Diag::Unit} else {Diag::NonUnit},a,b).unwrap();
            }
            #[cfg(not(oxi))]
            {
                use faer::{linalg::triangular_solve::*,MatRef,MatMut,Par};
                let a=MatRef::from_column_major_slice_with_stride(a,d,d,lda).as_dyn_stride();
                let b=MatMut::from_column_major_slice_with_stride_mut(b,m,n,ldb).as_dyn_stride_mut();
                let a=if tr^!left {a.transpose()} else {a};
                let b=if left {b} else {b.transpose_mut()};
                match (lower^tr^!left,unit) {
                    (true,true)=>solve_unit_lower_triangular_in_place(a,b,Par::Seq),
                    (true,false)=>solve_lower_triangular_in_place(a,b,Par::Seq),
                    (false,true)=>solve_unit_upper_triangular_in_place(a,b,Par::Seq),
                    (false,false)=>solve_upper_triangular_in_place(a,b,Par::Seq),
                }
            }
        }
    };
}
adapter!(trsm_f64,f64);
adapter!(trsm_f32,f32);
