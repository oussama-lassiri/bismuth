//! Untimed: the shapes that are timed are also compared, so a wrong fast path cannot win.

/// Runs one product in each library on private copies of `c` and panics unless the results agree. The bound is
/// `bench_dominance`'s, `10 eps sqrt(k)`, for operands and `c` at most 1 in magnitude.
pub fn same<T: Copy + Into<f64>>(name: &str, k: usize, eps: f64, c: &[T], openblas: impl FnOnce(&mut [T]),
    bismuth: impl FnOnce(&mut [T])) {
    let (mut expected, mut got) = (c.to_vec(), c.to_vec());
    openblas(&mut expected);
    bismuth(&mut got);
    let bound = 10.0 * eps * (k as f64).sqrt();
    for (i, (&want, &have)) in expected.iter().zip(&got).enumerate() {
        let (want, have): (f64, f64) = (want.into(), have.into());
        assert!((have - want).abs() <= bound, "{name}: element {i} is {have}, OpenBLAS has {want} (bound {bound:.1e})");
    }
}
