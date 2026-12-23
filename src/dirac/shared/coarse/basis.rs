use super::*;
use crate::dirac::{cadd, cconj, cmul, csub, gauge::Rng, C64};

pub(super) struct Basis {
    pub vectors: usize,
    width: usize,
    // [packed site][spin-colour][column within spin pair]
    data: Vec<Complex>,
}

fn orthogonalize(rows: &mut [Complex], n: usize, half: usize) -> bool {
    let count = rows.len() / (12 * n);
    let mut basis: Vec<Vec<C64>> = Vec::new();
    let mut independent = false;
    for k in 0..n {
        let indices =
            || (0..count).flat_map(|j| (0..6).map(move |a| (12 * j + 6 * half + a) * n + k));
        let mut v: Vec<_> = indices().map(|i| rows[i].map(f64::from)).collect();
        let norm2 = |v: &[C64]| v.iter().map(|[a, b]| a * a + b * b).sum::<f64>();
        let original = norm2(&v);
        for _ in 0..2 {
            for q in &basis {
                let t = q
                    .iter()
                    .zip(&v)
                    .fold([0.; 2], |acc, (&a, &b)| cadd(acc, cmul(cconj(a), b)));
                for (a, &b) in v.iter_mut().zip(q) {
                    *a = csub(*a, cmul(b, t));
                }
            }
        }
        let norm = norm2(&v);
        if !norm.is_finite() {
            return false;
        }
        if norm <= (original * 1e-10).max(1e-60) {
            for i in indices() {
                rows[i] = [0.; 2];
            }
            continue;
        }
        independent = true;
        let scale = norm.sqrt().recip();
        for (i, u) in indices().zip(&mut v) {
            *u = u.map(|x| x * scale);
            rows[i] = u.map(|x| x as f32);
        }
        basis.push(v);
    }
    independent
}

impl Basis {
    pub(super) fn build(
        p: &mut Patches,
        n: usize,
        seed: Option<&[Site]>,
        mut save: Option<&mut Vec<Field>>,
    ) -> Option<Self> {
        Self::from_samples(p, n, seed, |p, start, sample, r| {
            // Smooth random guesses for D x = 0. Keep the global probes
            // only for the optional inverse iteration, before local QR.
            parallel(sample.chunks_mut(128).enumerate(), |(j, part)| {
                let mut rng = Rng(118 + (j + 1) as u64 * 7919 + start as u64);
                for a in part.iter_mut().flatten().flatten() {
                    *a = rng.sym() as f32;
                }
            });
            r.fill(ZERO);
            p.subtract_image(sample, r);
            for _ in 0..18 {
                p.sweep(r, sample, 3);
            }
            if let Some(fields) = save.as_mut() {
                fields.push(sample.clone());
            }
        })
    }

    pub(super) fn improve(p: &mut Patches, grid: &Grid, probes: &[Field]) -> Option<Self> {
        Self::from_samples(p, grid.basis.vectors, None, |p, start, sample, r| {
            // One approximate inverse iteration per global probe. Expansion
            // overwrites sample; region repairs then add to that solution.
            r.copy_from_slice(&probes[start / 8]);
            grid.correct(p, r, sample, &mut Profile::default());
            for _ in 0..4 {
                p.sweep(r, sample, 3);
            }
        })
    }

    fn from_samples(
        p: &mut Patches,
        n: usize,
        seed: Option<&[Site]>,
        mut make: impl FnMut(&mut Patches, usize, &mut Field, &mut Field),
    ) -> Option<Self> {
        let width = p.width;
        let vol = p.ids.len();
        let mut data = vec![[0.; 2]; vol * 12 * n];
        let mut sample = vec![ZERO; vol];
        let mut r = vec![ZERO; vol];
        // A lane that had no source is zero everywhere and would be dropped: it keeps its own probe.
        let live: [bool; 4] = std::array::from_fn(|l| {
            seed.is_some_and(|old| old.iter().flatten().any(|x| x[2 * l] != 0.))
        });
        for start in (0..n).step_by(8) {
            make(p, start, &mut sample, &mut r);
            parallel(
                data.chunks_mut(128 * 12 * n).enumerate(),
                |(part, chunk)| {
                    for (offset, dst) in chunk.chunks_exact_mut(12 * n).enumerate() {
                        let i = part * 128 + offset;
                        for (a, row) in dst.chunks_exact_mut(n).enumerate() {
                            for (l, x) in row[start..].iter_mut().take(8).enumerate() {
                                // Even lanes from both spin groups seed at most
                                // four columns; keep independent probes as well.
                                let (src, k) = match seed {
                                    Some(old) if start == 0 && l < 4 && live[l] => (&old[i], 2 * l),
                                    _ => (&sample[i], l),
                                };
                                *x = [src[2 * a][k], src[2 * a + 1][k]];
                            }
                        }
                    }
                },
            );
        }
        let valid = std::sync::atomic::AtomicBool::new(true);
        parallel(data.chunks_mut(width * 12 * n), |rows| {
            for h in 0..2 {
                if !orthogonalize(rows, n, h) {
                    valid.store(false, std::sync::atomic::Ordering::Relaxed);
                }
            }
        });
        valid.into_inner().then_some(Self {
            vectors: n,
            width,
            data,
        })
    }

    fn site(&self, i: usize) -> &[Complex] {
        let len = 12 * self.vectors;
        &self.data[i * len..(i + 1) * len]
    }

    pub(super) fn columns(&self, start: usize, out: &mut [Site]) {
        let n = self.vectors;
        parallel(out.chunks_mut(128).enumerate(), |(j, part)| {
            for (p, dst) in part.iter_mut().enumerate() {
                *dst = ZERO;
                for (a, row) in self.site(128 * j + p).chunks_exact(n).enumerate() {
                    for (k, &[re, im]) in row.iter().enumerate() {
                        let col = k + a / 6 * n;
                        if (start..start + 8).contains(&col) {
                            dst[2 * a][col - start] = re;
                            dst[2 * a + 1][col - start] = im;
                        }
                    }
                }
            }
        });
    }

    pub(super) fn reduce(&self, i: usize, x: &Site, y: &mut [Batch]) {
        let n = self.vectors;
        for (a, row) in self.site(i).chunks_exact(n).enumerate() {
            let input = [x[a * 2], x[a * 2 + 1]];
            for (&[re, im], dst) in row.iter().zip(&mut y[a / 6 * n..]) {
                accumulate(dst, [re, -im], &input);
            }
        }
    }

    pub(super) fn restrict(&self, x: &[Site]) -> Vec<Batch> {
        let n = 2 * self.vectors;
        let mut y = vec![EMPTY; x.len() / self.width * n];
        parallel(y.chunks_mut(n).enumerate(), |(b, part)| {
            for i in b * self.width..(b + 1) * self.width {
                self.reduce(i, &x[i], part);
            }
        });
        y
    }

    pub(super) fn expand(&self, x: &[Batch], y: &mut [Site]) {
        let n = self.vectors;
        parallel(y.chunks_mut(self.width).enumerate(), |(b, part)| {
            for (j, site) in part.iter_mut().enumerate() {
                for (a, row) in self.site(b * self.width + j).chunks_exact(n).enumerate() {
                    let mut sum = EMPTY;
                    for (&coef, src) in row.iter().zip(&x[(2 * b + a / 6) * n..]) {
                        accumulate(&mut sum, coef, src);
                    }
                    site[2 * a] = sum[0];
                    site[2 * a + 1] = sum[1];
                }
            }
        });
    }
}

#[test]
fn dependent_and_invalid_samples_do_not_create_spurious_columns() {
    // The second sample is a complex multiple of the first; the third
    // stays independent. The opposite spin pair is empty.
    let mut rows = vec![[0.; 2]; 12 * 8];
    rows[0] = [1., 2.];
    rows[1] = [-2., 1.];
    rows[8 + 2] = [0., 3.];
    assert!(orthogonalize(&mut rows, 8, 0));
    assert_eq!(rows[1], [0., 0.]);
    assert_eq!(rows[10], [0., 1.]);
    assert!(!orthogonalize(&mut rows, 8, 1));
    rows[0][0] = f32::NAN;
    assert!(!orthogonalize(&mut rows, 8, 0));
}
