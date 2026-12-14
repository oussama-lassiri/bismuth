//! Comparison-only experiment. Repeat requested entries from the original operands.
//! Assumes moderate scales. Products and sum residuals must not overflow or underflow.
#[path = "../../src/bin/bench/meson.rs"]
mod replay;
use bismuth::complex::MesonOp::{self, Cross, Diagonal, Paired};
type Z = [f64; 2];

// TwoSum plus the residual of the rounded product. Keep low terms separate.
#[inline(always)]
fn add(sum: &mut Z, a: f64, b: f64) {
    let p = a*b;
    let y = sum[0]+p;
    let t = y-sum[0];
    sum[1] += (sum[0]-(y-t)) + (p-t) + a.mul_add(b, -p);
    sum[0] = y;
}

fn project(n: usize, op: MesonOp, input: &[Z]) -> Vec<Z> {
    let mut out = vec![[0.; 2]; n*n];
    let h = n/2;
    let threads = std::thread::available_parallelism().unwrap().get().min(4);
    std::thread::scope(|s| {
        let step = n.div_ceil(threads) * n;
        for (q, cols) in out.chunks_mut(step).enumerate() {
            s.spawn(move || {
                for (col, dst) in cols.chunks_exact_mut(n).enumerate() {
                    let x = &input[q*step+col*n..][..n];
                    match op {
                        Diagonal(d) => {
                            for (i, y) in dst.iter_mut().enumerate() {
                                *y = x[i].map(|v| d[i]*v);
                            }
                        }
                        Paired(a) | Cross(a) => {
                            let cross = matches!(op, Cross(_));
                            for block in 0..2 {
                                let offset = (block ^ usize::from(cross))*h;
                                let sign = if cross && block == 1 { -1. } else { 1. };
                                // Separate high and low vectors per component. Preserve the
                                // order of both products and additions in each output.
                                #[cfg(lanes)]
                                for start in (0..h).step_by(4) {
                                    let len = (h-start).min(4);
                                    let mut hi = [[0.;4];2];
                                    let mut lo = [[0.;4];2];
                                    for (row, &[u,v]) in a.chunks_exact(h).zip(&x[offset..]) {
                                        let mut a = [[0.;2];4];
                                        a[..len].copy_from_slice(&row[start..start+len]);
                                        for (op, factors) in [[u,v],[-v,u]].into_iter().enumerate() {
                                            for c in 0..2 {
                                                for j in 0..4 {
                                                    let mut s = [hi[c][j],lo[c][j]];
                                                    add(&mut s,a[j][op],factors[c]);
                                                    [hi[c][j],lo[c][j]] = s;
                                                }
                                            }
                                        }
                                    }
                                    for i in 0..len {
                                        dst[block*h+start+i] = std::array::from_fn(|c| sign*(hi[c][i]+lo[c][i]));
                                    }
                                }
                                // Fixed groups of complex rows. Keep adjacent real and imaginary
                                // values in the same vector and revisit the last group on a tail.
                                #[cfg(interleaved)]
                                for base in (0..h).step_by(4) {
                                    assert!(h >= 4);
                                    let start = base.min(h-4);
                                    let mut hi = [0.;8];
                                    let mut lo = [0.;8];
                                    for (row, &[u,v]) in a.chunks_exact(h).zip(&x[offset..]) {
                                        let z = &row[start..start+4];
                                        for op in 0..2 {
                                            let scale = if op == 0 { [u,v] } else { [-v,u] };
                                            for j in 0..8 {
                                                let mut pair = [hi[j],lo[j]];
                                                add(&mut pair,z[j/2][op],scale[j%2]);
                                                [hi[j],lo[j]] = pair;
                                            }
                                        }
                                    }
                                    for i in base-start..4 {
                                        dst[block*h+start+i] = std::array::from_fn(|c| sign*(hi[2*i+c]+lo[2*i+c]));
                                    }
                                }
                                #[cfg(not(any(lanes,interleaved)))]
                                for start in (0..h).step_by(16) {
                                    let len = (h-start).min(16);
                                    let mut sums = [[[0.; 2]; 2]; 16];
                                    for (row, &[u, v]) in a.chunks_exact(h).zip(&x[offset..]) {
                                        for (pair, &[r, i]) in sums[..len].iter_mut().zip(&row[start..]) {
                                            add(&mut pair[0], r, u);
                                            add(&mut pair[0], -i, v);
                                            add(&mut pair[1], r, v);
                                            add(&mut pair[1], i, u);
                                        }
                                    }
                                    for i in 0..len {
                                        dst[block*h+start+i] = sums[i].map(|[a, b]| sign*(a+b));
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }
    });
    out
}

fn main() {
    let mut args: Vec<_> = std::env::args().skip(1).collect();
    let index: usize = args.pop().unwrap().parse().unwrap();
    replay::run_with(&args, |n, sink, source, f, r, work, out| {
        bismuth::complex::meson_correlators_low_memory(n, sink, source, f, r, work, out);
        let start = std::time::Instant::now();
        let a = project(n, sink[index%sink.len()], f);
        let b = project(n, source[index/sink.len()], r);
        let mut sum = [[0.; 2]; 2];
        for (k, &[x,y]) in a.iter().enumerate() {
            let [u,v] = b[k%n*n+k/n];
            add(&mut sum[0], -x, u);
            add(&mut sum[0], y, v);
            add(&mut sum[1], -x, v);
            add(&mut sum[1], -y, u);
        }
        let corrected = sum.map(|[a,b]| a+b);
        eprintln!("{index},{:.3},{:?},{corrected:?}",start.elapsed().as_secs_f64()*1000.,out[index]);
        out[index] = corrected;
    });
}
