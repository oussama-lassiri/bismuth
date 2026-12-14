//! Independent ordinary complex BLAS control. Store one bank and stream
//! three columns of the other through a transposed complex GEMM.
use super::Vendor;
use bismuth::complex::MesonOp::{self, Cross, Diagonal, Paired};
type Z = [f64; 2];

impl Vendor {
    fn product(
        &self,
        (m, n, k): (usize, usize, usize),
        alpha: f64,
        (a, lda, ta): (&[Z], usize, bool),
        (b, ldb, tb): (&[Z], usize, bool),
        (c, ldc): (&mut [Z], usize),
    ) {
        let check = |len, ld: usize, h, w, tr| {
            let (rows, cols) = if tr { (w, h) } else { (h, w) };
            assert!(ld >= rows && rows > 0 && cols > 0);
            assert!(
                ld.checked_mul(cols - 1)
                    .and_then(|v| v.checked_add(rows))
                    .unwrap()
                    <= len
            );
        };
        check(a.len(), lda, m, k, ta);
        check(b.len(), ldb, k, n, tb);
        check(c.len(), ldc, m, n, false);
        let int = |v| i32::try_from(v).unwrap();
        let op = |trans| if trans { 112 } else { 111 };
        // SAFETY: checked column-major leading dimensions and full logical
        // extents. Each complex entry is two consecutive doubles. C is disjoint
        // from both inputs. LP64 CBLAS consumes alpha and beta synchronously.
        unsafe {
            (self.z)(
                102,
                op(ta),
                op(tb),
                int(m),
                int(n),
                int(k),
                [alpha, 0.].as_ptr(),
                a.as_ptr().cast(),
                int(lda),
                b.as_ptr().cast(),
                int(ldb),
                [0., 0.].as_ptr(),
                c.as_mut_ptr().cast(),
                int(ldc),
            );
        }
    }

    fn project(&self, n: usize, op: MesonOp<'_>, f: &[Z], transpose: bool, out: &mut [Z]) {
        let h = n / 2;
        match op {
            Diagonal(d) => {
                for j in 0..n {
                    for i in 0..n {
                        let t = if transpose { j + i * n } else { i + j * n };
                        out[t] = f[i + j * n].map(|x| d[i] * x);
                    }
                }
            }
            Paired(matrix) | Cross(matrix) => {
                for row in 0..2 {
                    let cross = matches!(op, Cross(_));
                    let start = if cross { 1 - row } else { row };
                    let scale = if cross && row == 1 { -1. } else { 1. };
                    let panel = &f[start * h..];
                    if transpose {
                        self.product(
                            (n, h, h),
                            scale,
                            (panel, n, true),
                            (matrix, h, true),
                            (&mut out[row * n * h..], n),
                        );
                    } else {
                        self.product(
                            (h, n, h),
                            scale,
                            (matrix, h, false),
                            (panel, n, false),
                            (&mut out[row * h..], n),
                        );
                    }
                }
            }
        }
    }

    pub(crate) fn table(
        &self,
        n: usize,
        sink: &[MesonOp<'_>],
        source: &[MesonOp<'_>],
        f: &[Z],
        r: &[Z],
        work: &mut Vec<Z>,
        out: &mut [Z],
    ) {
        const BLOCK: usize = 3;
        let nn = n.checked_mul(n).unwrap();
        let s = sink.len();
        work.resize(nn.checked_mul(s + BLOCK).unwrap(), [0.; 2]);
        let (u, w) = work.split_at_mut(s * nn);
        for (&op, y) in sink.iter().zip(u.chunks_exact_mut(nn)) {
            self.project(n, op, f, false, y);
        }
        for (src, res) in source.chunks(BLOCK).zip(out.chunks_mut(s * BLOCK)) {
            for (&op, y) in src.iter().zip(w.chunks_exact_mut(nn)) {
                self.project(n, op, r, true, y);
            }
            self.product(
                (s, src.len(), nn),
                -1.,
                (u, nn, true),
                (w, nn, false),
                (res, s),
            );
        }
    }
}
