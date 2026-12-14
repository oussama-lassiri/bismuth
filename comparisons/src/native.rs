//! LP64 CBLAS adapters, isolated from the library and frozen reference builds.
use super::*;
use libloading::Library;
type Dgemm = unsafe extern "C" fn(
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f64,
    *const f64,
    i32,
    *const f64,
    i32,
    f64,
    *mut f64,
    i32,
);
type BatchFn = unsafe extern "C" fn(
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f64,
    *const f64,
    i32,
    i32,
    *const f64,
    i32,
    i32,
    f64,
    *mut f64,
    i32,
    i32,
    i32,
);
type Zgemm = unsafe extern "C" fn(
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    *const f64,
    *const f64,
    i32,
    *const f64,
    i32,
    *const f64,
    *mut f64,
    i32,
);
type SyrkFn =
    unsafe extern "C" fn(i32, i32, i32, i32, i32, f64, *const f64, i32, f64, *mut f64, i32);

pub(super) struct Vendor {
    name: &'static str,
    _handle: Library,
    gemm: Dgemm,
    z: Zgemm,
    z3: Option<Zgemm>,
    syrk: SyrkFn,
    pub(super) batch: Option<BatchFn>,
}
impl Vendor {
    pub(super) fn load(threads: usize, outer: bool) -> Vec<Self> {
        let n = if outer { 1 } else { threads };
        let mut vendors = Vec::new();
        for (name, key, control) in [
            ("openblas", "OB_LIB", "OPENBLAS_NUM_THREADS"),
            ("onemkl", "MKL_LIB", "MKL_NUM_THREADS"),
            ("blis", "BLIS_LIB", "BLIS_NUM_THREADS"),
        ] {
            let Some(path) = std::env::var_os(key) else {
                continue;
            };
            assert_eq!(
                std::env::var(control).unwrap().parse::<usize>().unwrap(),
                n,
                "set {control}={n}"
            );
            if key == "MKL_LIB" {
                assert_eq!(std::env::var("MKL_INTERFACE_LAYER").as_deref(), Ok("LP64"));
            }
            eprintln!("{key}={path:?} {control}={n}");
            // SAFETY: the documented inputs are trusted LP64 vendor CBLAS libraries.
            // These fixed prototypes use 32-bit blasint and pointers to adjacent
            // doubles for complex values. Keep the handle alive for all calls.
            unsafe {
                let lib = Library::new(path).unwrap();
                vendors.push(Self {
                    name,
                    gemm: *lib.get(b"cblas_dgemm").unwrap(),
                    z: *lib.get(b"cblas_zgemm").unwrap(),
                    z3: lib.get(b"cblas_zgemm3m").ok().map(|f| *f),
                    syrk: *lib.get(b"cblas_dsyrk").unwrap(),
                    batch: lib.get(b"cblas_dgemm_batch_strided").ok().map(|f| *f),
                    _handle: lib,
                });
            }
        }
        vendors
    }
    pub(super) fn add<'a>(
        &'a self,
        case: &'a Case,
        threads: usize,
        outer: bool,
        jobs: &mut Vec<Runner<'a>>,
    ) {
        let &Case {
            op,
            m,
            n,
            k,
            count,
            ref a,
            ref b,
        } = case;
        let lanes = if op == Complex { 2 } else { 1 };
        assert_eq!(a.len(), m * k * lanes * count);
        assert_eq!(b.len(), n * k * lanes * count);
        assert!(op != Syrk || m == n);
        let int = |v: usize| i32::try_from(v).unwrap();
        let (r, s, t) = (int(m), int(n), int(k));
        if op == Batch && outer {
            let gemm = self.gemm;
            jobs.push((
                format!("{}-outer", self.name),
                Box::new(move |dst| {
                    assert_eq!(dst.len(), m * n * count);
                    let width = count.div_ceil(threads);
                    std::thread::scope(|scope| {
                        for ((x, y), z) in a
                            .chunks(width * m * k)
                            .zip(b.chunks(width * k * n))
                            .zip(dst.chunks_mut(width * m * n))
                        {
                            scope.spawn(move || {
                                for ((aa, bb), cc) in x
                                    .chunks_exact(m * k)
                                    .zip(y.chunks_exact(k * n))
                                    .zip(z.chunks_exact_mut(m * n))
                                {
                                    // SAFETY: the three disjoint, complete, column-major matrices
                                    // have the sizes and pitches checked above. Vendor is single-threaded.
                                    unsafe {
                                        gemm(
                                            102,
                                            111,
                                            111,
                                            r,
                                            s,
                                            t,
                                            1.,
                                            aa.as_ptr(),
                                            r,
                                            bb.as_ptr(),
                                            t,
                                            0.,
                                            cc.as_mut_ptr(),
                                            r,
                                        )
                                    }
                                }
                            });
                        }
                    });
                }),
            ));
            return;
        }
        if op == Batch && self.batch.is_none() {
            return;
        }
        let mut add = |name: String, z: Zgemm| {
            jobs.push((
                name,
                Box::new(move |dst| {
                    assert_eq!(dst.len(), m * n * lanes * count);
                    // SAFETY: all extents are validated, dimensions and strides fit i32.
                    // CBLAS NN or TN, non-overlapping output, complex alpha/beta
                    // each contain two adjacent doubles and live until the call returns.
                    unsafe {
                        match op {
                            Transposed => (self.gemm)(
                                102,
                                112,
                                111,
                                r,
                                s,
                                t,
                                -1.25,
                                a.as_ptr(),
                                t,
                                b.as_ptr(),
                                t,
                                0.5,
                                dst.as_mut_ptr(),
                                r,
                            ),
                            Gemm => (self.gemm)(
                                102,
                                111,
                                111,
                                r,
                                s,
                                t,
                                1.,
                                a.as_ptr(),
                                r,
                                b.as_ptr(),
                                t,
                                0.,
                                dst.as_mut_ptr(),
                                r,
                            ),
                            Complex => z(
                                102,
                                111,
                                111,
                                r,
                                s,
                                t,
                                [1., 0.].as_ptr(),
                                a.as_ptr(),
                                r,
                                b.as_ptr(),
                                t,
                                [0., 0.].as_ptr(),
                                dst.as_mut_ptr(),
                                r,
                            ),
                            Syrk => (self.syrk)(
                                102,
                                122,
                                111,
                                r,
                                t,
                                1.,
                                a.as_ptr(),
                                r,
                                0.,
                                dst.as_mut_ptr(),
                                r,
                            ),
                            // Same bytes as row-major C^T = B^T A^T. The column-major
                            // branch of OpenBLAS 0.3.34 checks unset leading dimensions.
                            Batch => (self.batch.unwrap())(
                                101,
                                111,
                                111,
                                s,
                                r,
                                t,
                                1.,
                                b.as_ptr(),
                                t,
                                int(k * n),
                                a.as_ptr(),
                                r,
                                int(m * k),
                                0.,
                                dst.as_mut_ptr(),
                                r,
                                int(m * n),
                                int(count),
                            ),
                        }
                    }
                }),
            ));
        };
        add(self.name.into(), self.z);
        if op == Complex {
            if let Some(z) = self.z3 {
                add(format!("{}-3m", self.name), z);
            }
        }
    }
}

type Dgesv = unsafe extern "C" fn(
    *const i32,
    *const i32,
    *mut f64,
    *const i32,
    *mut i32,
    *mut f64,
    *const i32,
    *mut i32,
);
impl Vendor {
    pub(super) fn solver(
        &self,
    ) -> Option<(
        &'static str,
        impl Fn(usize, usize, &[f64], &[f64]) -> Vec<f64> + '_,
    )> {
        if self.name == "blis" {
            return None;
        }
        // SAFETY: require LP64 Fortran LAPACK with 32-bit integers. Borrow
        // the loaded library for the lifetime of the closure.
        let solve = unsafe {
            self._handle
                .get::<Dgesv>(b"dgesv_")
                .expect("use a LAPACK-enabled library for --solves")
        };
        Some((
            self.name,
            move |n: usize, cols: usize, a: &[f64], b: &[f64]| {
                assert!(n > 0 && cols > 0);
                assert_eq!(n.checked_mul(n), Some(a.len()));
                assert_eq!(n.checked_mul(cols), Some(b.len()));
                let (mut aa, mut x, mut piv) = (a.to_vec(), b.to_vec(), vec![0i32; n]);
                let (d, r) = (i32::try_from(n).unwrap(), i32::try_from(cols).unwrap());
                let mut info = -1;
                // SAFETY: two owned packed column-major buffers, n separate
                // pivot slots, valid dimensions and no CHARACTER arguments.
                unsafe {
                    solve(
                        &d,
                        &r,
                        aa.as_mut_ptr(),
                        &d,
                        piv.as_mut_ptr(),
                        x.as_mut_ptr(),
                        &d,
                        &mut info,
                    );
                }
                assert_eq!(info, 0);
                x
            },
        ))
    }
}

mod trace;
