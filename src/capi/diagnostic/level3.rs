use super::{invalid, BlasInt, c_int, Routine};
use crate::capi::{diag, layout, side, uplo};

pub(in crate::capi) fn bad_gemm(name: Routine, order: c_int, ta: c_int, tb: c_int,
    m: BlasInt, n: BlasInt, k: BlasInt, lda: BlasInt, ldb: BlasInt, ldc: BlasInt) -> bool {
    let (ta, tb, m, n, lda, ldb) = if order == 101 { (tb, ta, n, m, ldb, lda) } else { (ta, tb, m, n, lda, ldb) };
    let ar = if matches!(ta, 111 | 114) { m } else { k };
    let br = if matches!(tb, 111 | 114) { k } else { n };
    invalid(name, &[(0, layout(order).is_none()), (1, !(111..=114).contains(&ta)),
        (2, !(111..=114).contains(&tb)), (3, m < 0), (4, n < 0), (5, k < 0),
        (8, lda < ar.max(1)), (10, ldb < br.max(1)), (13, ldc < m.max(1))])
}

pub(in crate::capi) fn bad_triangular_mm(name: Routine, order: c_int, sd: c_int, up: c_int,
    ta: c_int, dg: c_int, m: BlasInt, n: BlasInt, lda: BlasInt, ldb: BlasInt) -> bool {
    let size_a = if sd == 141 { m } else { n };
    let (m, n) = if order == 101 { (n, m) } else { (m, n) };
    invalid(name, &[(0, layout(order).is_none()), (1, side(sd).is_none()), (2, uplo(up).is_none()),
        (3, !(111..=114).contains(&ta)), (4, diag(dg).is_none()), (5, m < 0), (6, n < 0),
        (9, lda < size_a.max(1)), (11, ldb < m.max(1))])
}

pub(in crate::capi) fn bad_rankk(name: Routine, order: c_int, up: c_int, tr: c_int,
    trans_valid: bool, n: BlasInt, k: BlasInt, lda: BlasInt, ldb: Option<BlasInt>, ldc: BlasInt) -> bool {
    let ar = if matches!(tr, 111 | 114) != (order == 101) { n } else { k };
    let c_arg = if ldb.is_some() { 12 } else { 10 };
    invalid(name, &[(0, layout(order).is_none()), (1, uplo(up).is_none()), (2, !trans_valid),
        (3, n < 0), (4, k < 0), (7, lda < ar.max(1)), (9, ldb.is_some_and(|ld| ld < ar.max(1))),
        (c_arg, ldc < n.max(1))])
}

#[test]
fn a_leading_dimension_is_at_least_one() {
    use crate::capi::diagnostic::{reported, routine};
    let name = const { routine("cblas_dgemm") };
    for order in [101, 102] {
        // A row-major product is checked as the column-major one of the transposes, so A and B change their numbers.
        let numbers = if order == 101 { [10, 8, 13] } else { [8, 10, 13] };
        for (i, number) in numbers.into_iter().enumerate() {
            let ld = |k| if k == i { 0 } else { 1 };
            let seen = reported(|| assert!(bad_gemm(name, order, 111, 111, 0, 0, 0, ld(0), ld(1), ld(2))));
            assert_eq!(seen, [("DGEMM".to_string(), number)], "order {order}, argument {i}");
        }
        assert!(!bad_gemm(name, order, 111, 111, 0, 0, 0, 1, 1, 1));
    }
}
