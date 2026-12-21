//! laph: distillation (LapH) eigenvectors of the 3D gauge-covariant Laplacian on 3D-APE-smeared links.
//!
//! Usage: laph <config> <n = L> <N_v> <output basis> [threads]      (T = 2n, n in {8, 16, 24})
//!        laph --selftest
//!
//! Per time slice t (Urrea-Nino thesis, Wuppertal 2023, eqs. 2.46-2.49 and 2.61):
//!   1. 3D APE smearing, N_APE steps (default 20), alpha (default 0.5), all links updated at once:
//!        U'_k(x) = Proj_SU(3)[ U_k(x) + alpha * sum_{j != k, j spatial} C_kj(x) ]   (no (1 - alpha) on U)
//!        C_kj(x) = U_j(x) U_k(x+j) U_j(x+k)^+ + U_j(x-j)^+ U_k(x-j) U_j(x-j+k)
//!      Proj_SU(3)(W) = argmax_{X in SU(3)} Re tr(X^+ W)  (Liang et al., PLB 307 (1993) 375), computed as
//!      polar factor W (W^+ W)^(-1/2) (scaled Newton), det phase removed (X det(X)^(-1/3), principal root),
//!      then Cabibbo-Marinari SU(2)-subgroup maximisation sweeps until the rotation angle is < 1e-15.
//!   2. The N_v lowest eigenpairs of -Lap, (-Lap v)(x) = 6 v(x) - sum_k [U'_k(x) v(x+k) + U'_k(x-k)^+ v(x-k)],
//!      periodic, by Chebyshev-filtered block subspace iteration (Zhou-Saad) with Rayleigh-Ritz, locking,
//!      per-column degree optimisation, and a guard block. N_v + 10 pairs are converged to ||r|| < 1e-11.
//!
//! Output: little-endian f64, [t][vector][xyz][colour][re,im], xyz = (x n + y) n + z, where (t, x, y, z)
//! are bismuth's Lattice coordinates (dims [T, n, n, n], links mu = 1, 2, 3 = x, y, z). This is the site
//! the consumers use: (((t n + z) n + y) n + x) / 2 + parity * V/2 (see --selftest, test "mapping").
//! <output>.evals: "t index eigenvalue residual" per line.
//! Env overrides (tests only): LAPH_APE_STEPS, LAPH_APE_ALPHA.

use bismuth::dirac::gauge::{random_gauge_transform, Rng};
use bismuth::dirac::{GaugeField, Lattice};
use std::cell::Cell;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

type C = [f64; 2];
type M3 = [C; 9];
const ZERO3: M3 = [[0.0; 2]; 9];
const ID3: M3 = [[1., 0.], [0., 0.], [0., 0.], [0., 0.], [1., 0.], [0., 0.], [0., 0.], [0., 0.], [1., 0.]];

// ---------------------------------------------------------------- complex 3x3 algebra
#[inline(always)]
fn cmul(a: C, b: C) -> C { [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]] }
#[inline(always)]
fn cadd(a: C, b: C) -> C { [a[0] + b[0], a[1] + b[1]] }
#[inline(always)]
fn csub(a: C, b: C) -> C { [a[0] - b[0], a[1] - b[1]] }
#[inline(always)]
fn conj(a: C) -> C { [a[0], -a[1]] }
#[inline(always)]
fn cabs2(a: C) -> f64 { a[0] * a[0] + a[1] * a[1] }
fn mmul(a: &M3, b: &M3) -> M3 {
    let mut c = ZERO3;
    for i in 0..3 { for j in 0..3 {
        let mut s = [0.0; 2];
        for k in 0..3 { s = cadd(s, cmul(a[i * 3 + k], b[k * 3 + j])); }
        c[i * 3 + j] = s;
    }}
    c
}
/// a b^+
fn mmul_dag(a: &M3, b: &M3) -> M3 {
    let mut c = ZERO3;
    for i in 0..3 { for j in 0..3 {
        let mut s = [0.0; 2];
        for k in 0..3 { s = cadd(s, cmul(a[i * 3 + k], conj(b[j * 3 + k]))); }
        c[i * 3 + j] = s;
    }}
    c
}
/// a^+ b
fn mdag_mul(a: &M3, b: &M3) -> M3 {
    let mut c = ZERO3;
    for i in 0..3 { for j in 0..3 {
        let mut s = [0.0; 2];
        for k in 0..3 { s = cadd(s, cmul(conj(a[k * 3 + i]), b[k * 3 + j])); }
        c[i * 3 + j] = s;
    }}
    c
}
fn mdet(a: &M3) -> C {
    let m = |i: usize, j: usize| a[i * 3 + j];
    let t0 = cmul(m(0, 0), csub(cmul(m(1, 1), m(2, 2)), cmul(m(1, 2), m(2, 1))));
    let t1 = cmul(m(0, 1), csub(cmul(m(1, 0), m(2, 2)), cmul(m(1, 2), m(2, 0))));
    let t2 = cmul(m(0, 2), csub(cmul(m(1, 0), m(2, 1)), cmul(m(1, 1), m(2, 0))));
    cadd(csub(t0, t1), t2)
}
fn minv(a: &M3) -> M3 {
    let m = |i: usize, j: usize| a[i * 3 + j];
    let d = mdet(a);
    let dn = cabs2(d);
    let di = [d[0] / dn, -d[1] / dn];
    let f = |p: C, q: C, r: C, s: C| cmul(csub(cmul(p, q), cmul(r, s)), di);
    [
        f(m(1, 1), m(2, 2), m(1, 2), m(2, 1)), f(m(0, 2), m(2, 1), m(0, 1), m(2, 2)), f(m(0, 1), m(1, 2), m(0, 2), m(1, 1)),
        f(m(1, 2), m(2, 0), m(1, 0), m(2, 2)), f(m(0, 0), m(2, 2), m(0, 2), m(2, 0)), f(m(0, 2), m(1, 0), m(0, 0), m(1, 2)),
        f(m(1, 0), m(2, 1), m(1, 1), m(2, 0)), f(m(0, 1), m(2, 0), m(0, 0), m(2, 1)), f(m(0, 0), m(1, 1), m(0, 1), m(1, 0)),
    ]
}

/// Unitary polar factor W (W^+ W)^{-1/2} by the scaled Newton iteration X <- (g X + (g X)^{-+}) / 2.
fn polar(w: &M3) -> M3 {
    let mut x = *w;
    for it in 0..100 {
        let xi = minv(&x);
        let g = if it < 6 { cabs2(mdet(&x)).sqrt().powf(-1.0 / 3.0) } else { 1.0 };
        let mut diff = 0.0;
        let mut nx = ZERO3;
        for i in 0..3 { for j in 0..3 {
            let h = xi[j * 3 + i]; // (X^{-1})^+_{ij} = conj((X^{-1})_{ji})
            let v = [0.5 * (g * x[i * 3 + j][0] + h[0] / g), 0.5 * (g * x[i * 3 + j][1] - h[1] / g)];
            diff += cabs2(csub(v, x[i * 3 + j]));
            nx[i * 3 + j] = v;
        }}
        x = nx;
        if it >= 6 && diff < 1e-30 { break; }
    }
    x
}

/// Proj_SU(3)(W) = argmax over SU(3) of Re tr(X^+ W): polar start, det phase removal, then
/// Cabibbo-Marinari sweeps over the three SU(2) subgroups X <- g X, each g maximising exactly.
fn proj_su3(w: &M3) -> M3 { proj_su3_count(w).0 }
fn proj_su3_count(w: &M3) -> (M3, usize) {
    let mut x = polar(w);
    let d = mdet(&x);
    let phi = d[1].atan2(d[0]) / 3.0;
    let ph = [phi.cos(), -phi.sin()];
    for e in &mut x { *e = cmul(*e, ph); }
    let mut a = mmul_dag(w, &x); // A = W X^+, objective Re tr(g^+ A) for X <- g X
    let mut sweeps = 0;
    for _ in 0..1000 {
        sweeps += 1;
        let mut dev = 0.0f64;
        for &(i, j) in &[(0usize, 1usize), (1, 2), (0, 2)] {
            let (b00, b01, b10, b11) = (a[i * 3 + i], a[i * 3 + j], a[j * 3 + i], a[j * 3 + j]);
            let (p, q, r, s) = (b00[0] + b11[0], b00[1] - b11[1], b01[0] - b10[0], b01[1] + b10[1]);
            let nrm = (p * p + q * q + r * r + s * s).sqrt();
            if nrm == 0.0 { continue; }
            let (p, q, r, s) = (p / nrm, q / nrm, r / nrm, s / nrm);
            dev = dev.max(q * q + r * r + s * s + if p < 0.0 { 1.0 } else { 0.0 });
            let (h00, h01, h10, h11) = ([p, q], [r, s], [-r, s], [p, -q]);
            for c in 0..3 {
                let (xi, xj) = (x[i * 3 + c], x[j * 3 + c]);
                x[i * 3 + c] = cadd(cmul(h00, xi), cmul(h01, xj));
                x[j * 3 + c] = cadd(cmul(h10, xi), cmul(h11, xj));
            }
            for rr in 0..3 {
                let (ai, aj) = (a[rr * 3 + i], a[rr * 3 + j]);
                a[rr * 3 + i] = cadd(cmul(ai, conj(h00)), cmul(aj, conj(h01)));
                a[rr * 3 + j] = cadd(cmul(ai, conj(h10)), cmul(aj, conj(h11)));
            }
        }
        if dev < 1e-30 { break; }
    }
    (x, sweeps)
}

// ---------------------------------------------------------------- slice geometry, links, smearing
struct Geo {
    vol: usize,
    fwd: Vec<[u32; 3]>,
    bwd: Vec<[u32; 3]>,
}
impl Geo {
    fn new(n: usize) -> Self {
        let vol = n * n * n;
        let (mut fwd, mut bwd) = (vec![[0u32; 3]; vol], vec![[0u32; 3]; vol]);
        for x in 0..n { for y in 0..n { for z in 0..n {
            let s = (x * n + y) * n + z;
            let c = [x, y, z];
            for k in 0..3 {
                let (mut f, mut b) = (c, c);
                f[k] = (c[k] + 1) % n;
                b[k] = (c[k] + n - 1) % n;
                fwd[s][k] = ((f[0] * n + f[1]) * n + f[2]) as u32;
                bwd[s][k] = ((b[0] * n + b[1]) * n + b[2]) as u32;
            }
        }}}
        Geo { vol, fwd, bwd }
    }
}

/// Spatial links of slice t: out[s * 3 + k] = U_{k+1}(t, x, y, z), s = (x n + y) n + z.
fn extract_slice(gf: &GaugeField, t: usize, n: usize) -> Vec<M3> {
    let d = gf.lat.dims;
    let mut out = vec![ZERO3; n * n * n * 3];
    for x in 0..n { for y in 0..n { for z in 0..n {
        let s = (x * n + y) * n + z;
        let id = gf.lat.eo_of_lex[Lattice::lex_of(d, [t, x, y, z])];
        for k in 0..3 {
            let u = gf.link(id, k + 1);
            out[s * 3 + k] = [u[0][0], u[0][1], u[0][2], u[1][0], u[1][1], u[1][2], u[2][0], u[2][1], u[2][2]];
        }
    }}}
    out
}

fn ape(links: &[M3], g: &Geo, steps: usize, alpha: f64) -> Vec<M3> {
    let mut u = links.to_vec();
    let mut nu = vec![ZERO3; u.len()];
    for _ in 0..steps {
        for s in 0..g.vol {
            for mu in 0..3 {
                let mut st = ZERO3;
                for nv in 0..3 {
                    if nv == mu { continue; }
                    let (sn, sm) = (g.fwd[s][nv] as usize, g.fwd[s][mu] as usize);
                    let f = mmul_dag(&mmul(&u[s * 3 + nv], &u[sn * 3 + mu]), &u[sm * 3 + nv]);
                    let sb = g.bwd[s][nv] as usize;
                    let sbm = g.fwd[sb][mu] as usize;
                    let b = mmul(&mdag_mul(&u[sb * 3 + nv], &u[sb * 3 + mu]), &u[sbm * 3 + nv]);
                    for e in 0..9 { st[e] = cadd(st[e], cadd(f[e], b[e])); }
                }
                let mut w = u[s * 3 + mu];
                for e in 0..9 { w[e] = [w[e][0] + alpha * st[e][0], w[e][1] + alpha * st[e][1]]; }
                nu[s * 3 + mu] = proj_su3(&w);
            }
        }
        std::mem::swap(&mut u, &mut nu);
    }
    u
}

// ---------------------------------------------------------------- Laplacian on LN packed columns
// Packed chunk: p[e * LN + l] = column l, real index e = 2 * (3 s + c) + reim.
const LN: usize = 8;
const SB: usize = 6 * LN;

#[inline(always)]
fn lap_body(links: &[M3], fwd: &[[u32; 3]], bwd: &[[u32; 3]], y: &[f64], x: Option<&[f64]>, out: &mut [f64],
            diag: f64, s1: f64, s2: f64) {
    let vol = fwd.len();
    assert!(y.len() == vol * SB && out.len() == vol * SB && links.len() == vol * 3);
    for s in 0..vol {
        let mut acc = [0.0f64; SB];
        for k in 0..3 {
            let u = &links[s * 3 + k];
            let f = fwd[s][k] as usize;
            let vf: &[f64; SB] = y[f * SB..f * SB + SB].try_into().unwrap();
            for a in 0..3 { for b in 0..3 {
                let [ur, ui] = u[a * 3 + b];
                for l in 0..LN {
                    let (vr, vi) = (vf[2 * b * LN + l], vf[(2 * b + 1) * LN + l]);
                    acc[2 * a * LN + l] = ur.mul_add(vr, (-ui).mul_add(vi, acc[2 * a * LN + l]));
                    acc[(2 * a + 1) * LN + l] = ur.mul_add(vi, ui.mul_add(vr, acc[(2 * a + 1) * LN + l]));
                }
            }}
            let bk = bwd[s][k] as usize;
            let ub = &links[bk * 3 + k];
            let vb: &[f64; SB] = y[bk * SB..bk * SB + SB].try_into().unwrap();
            for a in 0..3 { for b in 0..3 {
                let [ur, um] = ub[b * 3 + a];
                let ui = -um;
                for l in 0..LN {
                    let (vr, vi) = (vb[2 * b * LN + l], vb[(2 * b + 1) * LN + l]);
                    acc[2 * a * LN + l] = ur.mul_add(vr, (-ui).mul_add(vi, acc[2 * a * LN + l]));
                    acc[(2 * a + 1) * LN + l] = ur.mul_add(vi, ui.mul_add(vr, acc[(2 * a + 1) * LN + l]));
                }
            }}
        }
        let ys: &[f64; SB] = y[s * SB..s * SB + SB].try_into().unwrap();
        let o: &mut [f64; SB] = (&mut out[s * SB..s * SB + SB]).try_into().unwrap();
        match x {
            Some(x) => {
                let xs: &[f64; SB] = x[s * SB..s * SB + SB].try_into().unwrap();
                for e in 0..SB { o[e] = s1 * diag.mul_add(ys[e], -acc[e]) - s2 * xs[e]; }
            }
            None => for e in 0..SB { o[e] = s1 * diag.mul_add(ys[e], -acc[e]); },
        }
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn lap_avx(links: &[M3], fwd: &[[u32; 3]], bwd: &[[u32; 3]], y: &[f64], x: Option<&[f64]>, out: &mut [f64],
                  diag: f64, s1: f64, s2: f64) {
    lap_body(links, fwd, bwd, y, x, out, diag, s1, s2)
}

struct Lap<'a> {
    links: &'a [M3],
    geo: &'a Geo,
    avx: bool,
    mv: Cell<usize>,
}
impl<'a> Lap<'a> {
    fn new(links: &'a [M3], geo: &'a Geo) -> Self {
        #[cfg(target_arch = "x86_64")]
        let avx = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let avx = false;
        Lap { links, geo, avx, mv: Cell::new(0) }
    }
    fn n2(&self) -> usize { 6 * self.geo.vol }
    /// out = s1 * ((diag) y - hop(y)) - s2 * x, where -Lap = 6 - hop.
    fn apply(&self, y: &[f64], x: Option<&[f64]>, out: &mut [f64], diag: f64, s1: f64, s2: f64) {
        self.mv.set(self.mv.get() + 1);
        #[cfg(target_arch = "x86_64")]
        if self.avx {
            // SAFETY: avx2 and fma were detected at runtime on this CPU.
            unsafe { lap_avx(self.links, &self.geo.fwd, &self.geo.bwd, y, x, out, diag, s1, s2) };
            return;
        }
        lap_body(self.links, &self.geo.fwd, &self.geo.bwd, y, x, out, diag, s1, s2)
    }
}

fn pack(v: &[f64], n2: usize, c0: usize, c1: usize, p: &mut [f64]) {
    for l in 0..LN {
        if c0 + l < c1 {
            let col = &v[(c0 + l) * n2..(c0 + l + 1) * n2];
            for e in 0..n2 { p[e * LN + l] = col[e]; }
        } else {
            for e in 0..n2 { p[e * LN + l] = 0.0; }
        }
    }
}
fn unpack(p: &[f64], l: usize, col: &mut [f64]) {
    for (e, c) in col.iter_mut().enumerate() { *c = p[e * LN + l]; }
}

// ---------------------------------------------------------------- dense kernels (column-major, interleaved)
#[cfg(target_arch = "x86_64")]
mod simd {
    use std::arch::x86_64::*;
    /// [re00, im00, re01, im01, re10, im10, re11, im11] of conj(a_i) . b_j over len doubles (len % 4 == 0).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot2x2(a0: *const f64, a1: *const f64, b0: *const f64, b1: *const f64, len: usize) -> [f64; 8] {
        let z = _mm256_setzero_pd();
        let (mut r00, mut r01, mut r10, mut r11) = (z, z, z, z);
        let (mut i00, mut i01, mut i10, mut i11) = (z, z, z, z);
        let mut p = 0;
        while p < len {
            let va0 = _mm256_loadu_pd(a0.add(p));
            let va1 = _mm256_loadu_pd(a1.add(p));
            let vb0 = _mm256_loadu_pd(b0.add(p));
            let vb1 = _mm256_loadu_pd(b1.add(p));
            let sb0 = _mm256_permute_pd::<0b0101>(vb0);
            let sb1 = _mm256_permute_pd::<0b0101>(vb1);
            r00 = _mm256_fmadd_pd(va0, vb0, r00);
            i00 = _mm256_fmadd_pd(va0, sb0, i00);
            r01 = _mm256_fmadd_pd(va0, vb1, r01);
            i01 = _mm256_fmadd_pd(va0, sb1, i01);
            r10 = _mm256_fmadd_pd(va1, vb0, r10);
            i10 = _mm256_fmadd_pd(va1, sb0, i10);
            r11 = _mm256_fmadd_pd(va1, vb1, r11);
            i11 = _mm256_fmadd_pd(va1, sb1, i11);
            p += 4;
        }
        let mut t = [[0.0f64; 4]; 8];
        for (k, v) in [r00, i00, r01, i01, r10, i10, r11, i11].into_iter().enumerate() {
            _mm256_storeu_pd(t[k].as_mut_ptr(), v);
        }
        let mut o = [0.0; 8];
        for k in 0..4 {
            o[2 * k] = (t[2 * k][0] + t[2 * k][1]) + (t[2 * k][2] + t[2 * k][3]);
            o[2 * k + 1] = (t[2 * k + 1][0] - t[2 * k + 1][1]) + (t[2 * k + 1][2] - t[2 * k + 1][3]);
        }
        o
    }
    /// out[0..8] = 4 complex rows of column j0, out[8..16] of column j1; ap: na x 8, qp: na x 4.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn nn_tile(ap: *const f64, qp: *const f64, na: usize, out: &mut [f64; 16]) {
        let z = _mm256_setzero_pd();
        let (mut c0a, mut c0b, mut c1a, mut c1b) = (z, z, z, z);
        let (mut d0a, mut d0b, mut d1a, mut d1b) = (z, z, z, z);
        for i in 0..na {
            let v0 = _mm256_loadu_pd(ap.add(i * 8));
            let v1 = _mm256_loadu_pd(ap.add(i * 8 + 4));
            let s0 = _mm256_permute_pd::<0b0101>(v0);
            let s1 = _mm256_permute_pd::<0b0101>(v1);
            let q = qp.add(i * 4);
            let qr0 = _mm256_broadcast_sd(&*q);
            let qi0 = _mm256_broadcast_sd(&*q.add(1));
            let qr1 = _mm256_broadcast_sd(&*q.add(2));
            let qi1 = _mm256_broadcast_sd(&*q.add(3));
            c0a = _mm256_fmadd_pd(v0, qr0, c0a);
            c0b = _mm256_fmadd_pd(s0, qi0, c0b);
            c1a = _mm256_fmadd_pd(v1, qr0, c1a);
            c1b = _mm256_fmadd_pd(s1, qi0, c1b);
            d0a = _mm256_fmadd_pd(v0, qr1, d0a);
            d0b = _mm256_fmadd_pd(s0, qi1, d0b);
            d1a = _mm256_fmadd_pd(v1, qr1, d1a);
            d1b = _mm256_fmadd_pd(s1, qi1, d1b);
        }
        _mm256_storeu_pd(out.as_mut_ptr(), _mm256_addsub_pd(c0a, c0b));
        _mm256_storeu_pd(out.as_mut_ptr().add(4), _mm256_addsub_pd(c1a, c1b));
        _mm256_storeu_pd(out.as_mut_ptr().add(8), _mm256_addsub_pd(d0a, d0b));
        _mm256_storeu_pd(out.as_mut_ptr().add(12), _mm256_addsub_pd(d1a, d1b));
    }
}

fn dot2x2_generic(a0: &[f64], a1: &[f64], b0: &[f64], b1: &[f64]) -> [f64; 8] {
    let mut o = [0.0; 8];
    for (k, (a, b)) in [(a0, b0), (a0, b1), (a1, b0), (a1, b1)].into_iter().enumerate() {
        let (mut re, mut im) = (0.0, 0.0);
        for p in (0..a.len()).step_by(2) {
            re += a[p] * b[p] + a[p + 1] * b[p + 1];
            im += a[p] * b[p + 1] - a[p + 1] * b[p];
        }
        o[2 * k] = re;
        o[2 * k + 1] = im;
    }
    o
}

fn have_avx() -> bool {
    #[cfg(target_arch = "x86_64")]
    { is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") }
    #[cfg(not(target_arch = "x86_64"))]
    { false }
}

const RBD: usize = 128; // row block, doubles

/// out[i * nb + j] = sum_r conj(a_i[r]) b_j[r]; a, b: na / nb contiguous columns of n2 doubles.
fn gram(a: &[f64], na: usize, b: &[f64], nb: usize, n2: usize, herm: bool) -> Vec<C> {
    assert!(a.len() >= na * n2 && b.len() >= nb * n2 && n2 % 4 == 0);
    let avx = have_avx();
    let mut out = vec![[0.0; 2]; na * nb];
    let mut r0 = 0;
    while r0 < n2 {
        let r1 = (r0 + RBD).min(n2);
        for i0 in (0..na).step_by(2) {
            let i1 = (i0 + 1).min(na - 1);
            let js = if herm { i0 } else { 0 };
            for j0 in (js..nb).step_by(2) {
                let j1 = (j0 + 1).min(nb - 1);
                let (ca0, ca1) = (&a[i0 * n2 + r0..i0 * n2 + r1], &a[i1 * n2 + r0..i1 * n2 + r1]);
                let (cb0, cb1) = (&b[j0 * n2 + r0..j0 * n2 + r1], &b[j1 * n2 + r0..j1 * n2 + r1]);
                #[cfg(target_arch = "x86_64")]
                // SAFETY: four slices of equal length r1 - r0 (a multiple of 4) and avx2/fma detected.
                let o = if avx { unsafe { simd::dot2x2(ca0.as_ptr(), ca1.as_ptr(), cb0.as_ptr(), cb1.as_ptr(), r1 - r0) } }
                        else { dot2x2_generic(ca0, ca1, cb0, cb1) };
                #[cfg(not(target_arch = "x86_64"))]
                let o = { let _ = avx; dot2x2_generic(ca0, ca1, cb0, cb1) };
                let mut put = |i: usize, j: usize, re: f64, im: f64| { out[i * nb + j][0] += re; out[i * nb + j][1] += im; };
                put(i0, j0, o[0], o[1]);
                if j1 != j0 { put(i0, j1, o[2], o[3]); }
                if i1 != i0 {
                    put(i1, j0, o[4], o[5]);
                    if j1 != j0 { put(i1, j1, o[6], o[7]); }
                }
            }
        }
        r0 = r1;
    }
    if herm {
        assert_eq!(na, nb);
        for i in 0..na { for j in 0..i { out[i * nb + j] = conj(out[j * nb + i]); } }
    }
    out
}

/// y_j (=, or -=) sum_i a_i q[i * nb + j]; a: na columns, y: nb columns, n2 doubles each.
fn gemm_nn(a: &[f64], na: usize, q: &[C], nb: usize, y: &mut [f64], sub: bool, n2: usize) {
    assert!(a.len() >= na * n2 && y.len() >= nb * n2 && q.len() >= na * nb && n2 % 8 == 0);
    if na == 0 {
        if !sub { y[..nb * n2].fill(0.0); }
        return;
    }
    let avx = have_avx();
    let njp = nb.div_ceil(2);
    let mut qp = vec![0.0; njp * na * 4];
    for jp in 0..njp {
        let (j0, j1) = (2 * jp, (2 * jp + 1).min(nb - 1));
        for i in 0..na {
            let o = (jp * na + i) * 4;
            qp[o..o + 4].copy_from_slice(&[q[i * nb + j0][0], q[i * nb + j0][1], q[i * nb + j1][0], q[i * nb + j1][1]]);
        }
    }
    let mut ap = vec![0.0; (RBD / 8) * na * 8];
    let mut r0 = 0;
    while r0 < n2 {
        let len = RBD.min(n2 - r0);
        let nt = len / 8;
        for rt in 0..nt {
            for i in 0..na {
                let s = i * n2 + r0 + rt * 8;
                ap[(rt * na + i) * 8..(rt * na + i) * 8 + 8].copy_from_slice(&a[s..s + 8]);
            }
        }
        for jp in 0..njp {
            let j0 = 2 * jp;
            for rt in 0..nt {
                let mut out = [0.0f64; 16];
                let apt = &ap[rt * na * 8..(rt + 1) * na * 8];
                let qpt = &qp[jp * na * 4..(jp + 1) * na * 4];
                #[cfg(target_arch = "x86_64")]
                // SAFETY: apt holds na x 8 and qpt na x 4 doubles; avx2/fma detected.
                if avx { unsafe { simd::nn_tile(apt.as_ptr(), qpt.as_ptr(), na, &mut out) } } else { nn_tile_generic(apt, qpt, na, &mut out) }
                #[cfg(not(target_arch = "x86_64"))]
                { let _ = avx; nn_tile_generic(apt, qpt, na, &mut out) }
                for (jj, half) in [(j0, 0usize), (j0 + 1, 8)] {
                    if jj >= nb { continue; }
                    let d = &mut y[jj * n2 + r0 + rt * 8..jj * n2 + r0 + rt * 8 + 8];
                    if sub { for e in 0..8 { d[e] -= out[half + e]; } } else { d.copy_from_slice(&out[half..half + 8]); }
                }
            }
        }
        r0 += len;
    }
}
fn nn_tile_generic(ap: &[f64], qp: &[f64], na: usize, out: &mut [f64; 16]) {
    *out = [0.0; 16];
    for i in 0..na {
        for (h, (qr, qi)) in [(0usize, (qp[i * 4], qp[i * 4 + 1])), (8, (qp[i * 4 + 2], qp[i * 4 + 3]))] {
            for r in 0..4 {
                let (ar, ai) = (ap[i * 8 + 2 * r], ap[i * 8 + 2 * r + 1]);
                out[h + 2 * r] += ar * qr - ai * qi;
                out[h + 2 * r + 1] += ai * qr + ar * qi;
            }
        }
    }
}

// ---------------------------------------------------------------- small dense Hermitian algebra
/// Real symmetric tridiagonal QL with implicit shifts (tqli); d diag, e[i] couples i and i+1, z column-major.
fn tql(d: &mut [f64], e: &mut [f64], z: &mut [f64], n: usize) {
    for l in 0..n {
        let mut iter = 0;
        loop {
            let mut m = l;
            while m + 1 < n {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= f64::EPSILON * dd { break; }
                m += 1;
            }
            if m == l { break; }
            iter += 1;
            assert!(iter < 200, "tql: no convergence");
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + r.copysign(g));
            let (mut s, mut c, mut p) = (1.0, 1.0, 0.0);
            let mut i = m;
            let mut early = false;
            while i > l {
                i -= 1;
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    early = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                let (lo, hi) = z.split_at_mut((i + 1) * n);
                let zi = &mut lo[i * n..(i + 1) * n];
                let zi1 = &mut hi[..n];
                for k in 0..n {
                    let f = zi1[k];
                    zi1[k] = s * zi[k] + c * f;
                    zi[k] = c * zi[k] - s * f;
                }
            }
            if early { continue; }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
}

/// Hermitian eigensolver: returns ascending eigenvalues and Y (row-major, Y[r * k + c] = component r of vector c).
/// Householder (Hermitian reflectors) to complex tridiagonal, diagonal phase to real, tql, back-transform.
fn heev(h: &[C], k: usize) -> (Vec<f64>, Vec<C>) {
    let mut a = h.to_vec();
    for i in 0..k { for j in 0..i {
        let m = [(a[i * k + j][0] + a[j * k + i][0]) * 0.5, (a[i * k + j][1] - a[j * k + i][1]) * 0.5];
        a[i * k + j] = m;
        a[j * k + i] = conj(m);
    }}
    let mut beta = vec![[0.0; 2]; k];
    let mut refl: Vec<(Vec<C>, f64)> = Vec::with_capacity(k);
    let mut p = vec![[0.0; 2]; k];
    for col in 0..k.saturating_sub(2) {
        let m = k - col - 1;
        let x: Vec<C> = (0..m).map(|t| a[(col + 1 + t) * k + col]).collect();
        let tail: f64 = x[1..].iter().map(|z| cabs2(*z)).sum();
        if tail == 0.0 {
            beta[col] = x[0];
            refl.push((Vec::new(), 0.0));
            continue;
        }
        let xnorm = (tail + cabs2(x[0])).sqrt();
        let aa = cabs2(x[0]).sqrt();
        let phase = if aa > 0.0 { [x[0][0] / aa, x[0][1] / aa] } else { [1.0, 0.0] };
        let b = [-phase[0] * xnorm, -phase[1] * xnorm];
        let mut u = x;
        u[0] = csub(u[0], b);
        let tau = 2.0 / u.iter().map(|z| cabs2(*z)).sum::<f64>();
        let o = col + 1;
        for r in 0..m {
            let mut s = [0.0; 2];
            let row = &a[(o + r) * k + o..(o + r) * k + o + m];
            for c in 0..m { s = cadd(s, cmul(row[c], u[c])); }
            p[r] = [tau * s[0], tau * s[1]];
        }
        let mut up = 0.0;
        for r in 0..m { up += u[r][0] * p[r][0] + u[r][1] * p[r][1]; }
        let kk = 0.5 * tau * up;
        let w: Vec<C> = (0..m).map(|r| [p[r][0] - kk * u[r][0], p[r][1] - kk * u[r][1]]).collect();
        for r in 0..m {
            let row = &mut a[(o + r) * k + o..(o + r) * k + o + m];
            for c in 0..m {
                row[c] = csub(row[c], cadd(cmul(u[r], conj(w[c])), cmul(w[r], conj(u[c]))));
            }
        }
        beta[col] = b;
        refl.push((u, tau));
    }
    if k >= 2 { beta[k - 2] = a[(k - 1) * k + k - 2]; }
    let mut d: Vec<f64> = (0..k).map(|i| a[i * k + i][0]).collect();
    let mut e = vec![0.0; k];
    let mut delta = vec![[1.0, 0.0]; k];
    for i in 0..k.saturating_sub(1) {
        let ab = cabs2(beta[i]).sqrt();
        e[i] = ab;
        delta[i + 1] = if ab > 0.0 { cmul(delta[i], [beta[i][0] / ab, beta[i][1] / ab]) } else { delta[i] };
    }
    let mut z = vec![0.0; k * k];
    for i in 0..k { z[i * k + i] = 1.0; }
    tql(&mut d, &mut e, &mut z, k);
    let mut mm = vec![[0.0; 2]; k * k];
    for r in 0..k { for c in 0..k { mm[r * k + c] = [delta[r][0] * z[c * k + r], delta[r][1] * z[c * k + r]]; } }
    let mut s = vec![[0.0; 2]; k];
    for col in (0..refl.len()).rev() {
        let (u, tau) = &refl[col];
        if u.is_empty() { continue; }
        let o = col + 1;
        s.iter_mut().for_each(|v| *v = [0.0; 2]);
        for (t, ut) in u.iter().enumerate() {
            let row = &mm[(o + t) * k..(o + t + 1) * k];
            let cu = conj(*ut);
            for c in 0..k { s[c] = cadd(s[c], cmul(cu, row[c])); }
        }
        for c in 0..k { s[c] = [tau * s[c][0], tau * s[c][1]]; }
        for (t, ut) in u.iter().enumerate() {
            let row = &mut mm[(o + t) * k..(o + t + 1) * k];
            for c in 0..k { row[c] = csub(row[c], cmul(*ut, s[c])); }
        }
    }
    let mut idx: Vec<usize> = (0..k).collect();
    idx.sort_by(|&i, &j| d[i].partial_cmp(&d[j]).unwrap().then(i.cmp(&j)));
    let evals = idx.iter().map(|&i| d[i]).collect();
    let mut y = vec![[0.0; 2]; k * k];
    for r in 0..k { for (c, &ic) in idx.iter().enumerate() { y[r * k + c] = mm[r * k + ic]; } }
    (evals, y)
}

/// Upper R with G = R^+ R (row-major, R[i * k + j], j >= i), or None if not numerically positive definite.
fn chol_upper(g: &[C], k: usize) -> Option<Vec<C>> {
    let mut r = vec![[0.0; 2]; k * k];
    let scale = (0..k).map(|i| g[i * k + i][0]).fold(0.0f64, f64::max);
    for j in 0..k {
        let mut s = g[j * k + j][0];
        for m in 0..j { s -= cabs2(r[m * k + j]); }
        if !(s > 1e-13 * scale) { return None; }
        let rjj = s.sqrt();
        r[j * k + j] = [rjj, 0.0];
        for c in j + 1..k {
            let mut t = g[j * k + c];
            for m in 0..j { t = csub(t, cmul(conj(r[m * k + j]), r[m * k + c])); }
            r[j * k + c] = [t[0] / rjj, t[1] / rjj];
        }
    }
    Some(r)
}
/// Inverse of upper-triangular R (row-major).
fn tri_inv(r: &[C], k: usize) -> Vec<C> {
    let mut x = vec![[0.0; 2]; k * k];
    for c in 0..k {
        for i in (0..=c).rev() {
            let mut s = if i == c { [1.0, 0.0] } else { [0.0; 2] };
            for m in i + 1..=c { s = csub(s, cmul(r[i * k + m], x[m * k + c])); }
            let d = r[i * k + i];
            let dn = cabs2(d);
            x[i * k + c] = cmul(s, [d[0] / dn, -d[1] / dn]);
        }
    }
    x
}

fn nrm2(v: &[f64]) -> f64 { v.iter().map(|x| x * x).sum::<f64>().sqrt() }

// ---------------------------------------------------------------- Chebyshev-filtered subspace iteration
const TOL_LOCK: f64 = 1e-11;
const EXTRA: usize = 10;
const DEG0: usize = 16;
const MINDEG: usize = 6;
const MAXDEG: usize = 40;
const BUP: f64 = 12.0; // ||hop|| <= 6 for unitary links, so spec(-Lap) is in [0, 12]

struct Work {
    p: Vec<f64>,
    t1: Vec<f64>,
    t2: Vec<f64>,
}

struct SliceResult {
    evals: Vec<f64>,
    res: Vec<f64>,
    vecs: Vec<f64>,
    extra: Vec<f64>,
    iters: usize,
    matvecs: usize,
    ortho: f64,
    secs: f64,
}

/// p <- scaled Chebyshev filter of degree m damping [a, b], normalised to 1 at al (Zhou & Saad 2007, Alg. 4.2).
fn cheb_filter(lap: &Lap, wk: &mut Work, m: usize, a: f64, b: f64, al: f64) {
    let e = (b - a) / 2.0;
    let c = (b + a) / 2.0;
    let mut sigma = e / (al - c);
    let tau = 2.0 / sigma;
    lap.apply(&wk.p, None, &mut wk.t1, 6.0 - c, sigma / e, 0.0);
    // x = p, y = t1
    for _ in 2..=m {
        let sn = 1.0 / (tau - sigma);
        lap.apply(&wk.t1, Some(&wk.p), &mut wk.t2, 6.0 - c, 2.0 * sn / e, sigma * sn);
        std::mem::swap(&mut wk.p, &mut wk.t1); // p = old y
        std::mem::swap(&mut wk.t1, &mut wk.t2); // t1 = new y
        sigma = sn;
    }
    std::mem::swap(&mut wk.p, &mut wk.t1);
}

/// W[0..c1-c0] = (-Lap) V[c0..c1].
fn apply_cols(lap: &Lap, wk: &mut Work, v: &[f64], c0: usize, c1: usize, w: &mut [f64]) {
    let n2 = lap.n2();
    for q0 in (c0..c1).step_by(LN) {
        pack(v, n2, q0, c1.min(q0 + LN), &mut wk.p);
        lap.apply(&wk.p, None, &mut wk.t1, 6.0, 1.0, 0.0);
        for l in 0..LN.min(c1 - q0) {
            let j = q0 + l - c0;
            unpack(&wk.t1, l, &mut w[j * n2..(j + 1) * n2]);
        }
    }
}

fn residuals(lap: &Lap, wk: &mut Work, v: &[f64], c0: usize, c1: usize, theta: &[f64], res: &mut [f64]) {
    let n2 = lap.n2();
    for q0 in (c0..c1).step_by(LN) {
        pack(v, n2, q0, c1.min(q0 + LN), &mut wk.p);
        lap.apply(&wk.p, None, &mut wk.t1, 6.0, 1.0, 0.0);
        for l in 0..LN.min(c1 - q0) {
            let j = q0 + l;
            let th = theta[j];
            let mut s = 0.0;
            for e in 0..n2 {
                let r = wk.t1[e * LN + l] - th * wk.p[e * LN + l];
                s += r * r;
            }
            res[j] = s.sqrt();
        }
    }
}

fn normalize_cols(v: &mut [f64], c0: usize, c1: usize, n2: usize) {
    for j in c0..c1 {
        let col = &mut v[j * n2..(j + 1) * n2];
        let nr = nrm2(col);
        if nr > 0.0 { col.iter_mut().for_each(|x| *x /= nr); }
    }
}

/// Orthonormalise columns [c0, c1) against [0, c0) (two CGS passes) and among themselves (CholQR2).
fn orth_block(v: &mut [f64], w: &mut [f64], c0: usize, c1: usize, n2: usize, rng: &mut Rng) {
    let ka = c1 - c0;
    if ka == 0 { return; }
    normalize_cols(v, c0, c1, n2);
    for _ in 0..2 {
        if c0 > 0 {
            let (lk, act) = v.split_at_mut(c0 * n2);
            let cm = gram(lk, c0, act, ka, n2, false);
            gemm_nn(lk, c0, &cm, ka, &mut act[..ka * n2], true, n2);
        }
        normalize_cols(v, c0, c1, n2);
    }
    for pass in 0..3 {
        let act = &mut v[c0 * n2..c1 * n2];
        let g = gram(act, ka, act, ka, n2, true);
        let mut off = 0.0f64;
        for i in 0..ka { for j in 0..ka {
            let t = if i == j { [g[i * ka + j][0] - 1.0, g[i * ka + j][1]] } else { g[i * ka + j] };
            off = off.max(cabs2(t).sqrt());
        }}
        if off < 1e-14 { return; }
        if pass == 2 { break; }
        match chol_upper(&g, ka) {
            Some(r) => {
                let ri = tri_inv(&r, ka);
                gemm_nn(act, ka, &ri, ka, &mut w[..ka * n2], false, n2);
                act.copy_from_slice(&w[..ka * n2]);
            }
            None => break,
        }
    }
    mgs(v, c1, c0, n2, rng);
}

/// Fallback: modified Gram-Schmidt with reorthogonalisation; dependent columns are replaced by random ones.
fn mgs(v: &mut [f64], c1: usize, c0: usize, n2: usize, rng: &mut Rng) {
    for j in c0..c1 {
        for attempt in 0..4 {
            let before = nrm2(&v[j * n2..(j + 1) * n2]);
            for _ in 0..2 {
                for i in 0..j {
                    let (lo, hi) = v.split_at_mut(j * n2);
                    let vi = &lo[i * n2..(i + 1) * n2];
                    let vj = &mut hi[..n2];
                    let (mut re, mut im) = (0.0, 0.0);
                    for p in (0..n2).step_by(2) {
                        re += vi[p] * vj[p] + vi[p + 1] * vj[p + 1];
                        im += vi[p] * vj[p + 1] - vi[p + 1] * vj[p];
                    }
                    for p in (0..n2).step_by(2) {
                        let (ar, ai) = (vi[p], vi[p + 1]);
                        vj[p] -= re * ar - im * ai;
                        vj[p + 1] -= re * ai + im * ar;
                    }
                }
            }
            let col = &mut v[j * n2..(j + 1) * n2];
            let nr = nrm2(col);
            if nr > 1e-8 * before && nr > 0.0 {
                col.iter_mut().for_each(|x| *x /= nr);
                break;
            }
            assert!(attempt < 3, "mgs: cannot complete basis");
            col.iter_mut().for_each(|x| *x = rng.sym());
        }
    }
}

/// Rayleigh-Ritz on orthonormal columns [c0, c1): rotate to Ritz vectors, write ascending Ritz values.
fn rayleigh_ritz(lap: &Lap, wk: &mut Work, v: &mut [f64], w: &mut [f64], c0: usize, c1: usize, theta: &mut [f64]) {
    let n2 = lap.n2();
    let ka = c1 - c0;
    apply_cols(lap, wk, v, c0, c1, w);
    let h = gram(&v[c0 * n2..c1 * n2], ka, w, ka, n2, false);
    let (th, y) = heev(&h, ka);
    gemm_nn(&v[c0 * n2..c1 * n2], ka, &y, ka, &mut w[..ka * n2], false, n2);
    v[c0 * n2..c1 * n2].copy_from_slice(&w[..ka * n2]);
    theta[c0..c1].copy_from_slice(&th);
}

fn solve(lap: &Lap, nv: usize, seed: u64, verbose: bool) -> SliceResult {
    let t0 = Instant::now();
    let n2 = lap.n2();
    let nn = n2 / 2;
    let target = (nv + EXTRA).min(nn);
    let mut k = (nv + (nv / 4).max(48)).div_ceil(LN) * LN;
    k = k.min(nn);
    let kmax = (k + 64).min(nn);
    assert!(target <= k);
    let mut v = vec![0.0; kmax * n2];
    let mut w = vec![0.0; kmax * n2];
    let mut wk = Work { p: vec![0.0; n2 * LN], t1: vec![0.0; n2 * LN], t2: vec![0.0; n2 * LN] };
    let mut rng = Rng(seed);
    v[..k * n2].iter_mut().for_each(|x| *x = rng.sym());
    orth_block(&mut v, &mut w, 0, k, n2, &mut rng);
    let mut theta = vec![0.0; kmax];
    let mut res = vec![0.0; kmax];
    rayleigh_ritz(lap, &mut wk, &mut v, &mut w, 0, k, &mut theta);
    residuals(lap, &mut wk, &v, 0, k, &theta, &mut res);
    let mut nlock = 0;
    let mut iter = 0;
    loop {
        iter += 1;
        assert!(iter < 400, "no convergence after {iter} iterations");
        // Exact degeneracy across the block edge: enlarge the block.
        if k < kmax && theta[k - 1] - theta[target - 1] <= 1e-9 * theta[k - 1].abs().max(1.0) {
            let add = (kmax - k).min(16);
            v[k * n2..(k + add) * n2].iter_mut().for_each(|x| *x = rng.sym());
            orth_block(&mut v, &mut w, k, k + add, n2, &mut rng);
            k += add;
            rayleigh_ritz(lap, &mut wk, &mut v, &mut w, nlock, k, &mut theta);
            residuals(lap, &mut wk, &v, nlock, k, &theta, &mut res);
            if verbose { eprintln!("  block enlarged to {k}"); }
            continue;
        }
        let a = theta[k - 1];
        let al = theta[..k].iter().cloned().fold(f64::INFINITY, f64::min);
        let (e, c) = ((BUP - a) / 2.0, (BUP + a) / 2.0);
        let deg = |j: usize| -> usize {
            if iter == 1 { return DEG0; }
            let t = (theta[j] - c) / e;
            if t >= -1.0 - 1e-12 { return MAXDEG; }
            let rho = -t + (t * t - 1.0).sqrt();
            let m = ((res[j] / (0.1 * TOL_LOCK)).ln() / rho.ln()).ceil();
            (m.max(MINDEG as f64) as usize).min(MAXDEG)
        };
        let tf = Instant::now();
        for q0 in (nlock..k).step_by(LN) {
            let q1 = k.min(q0 + LN);
            let m = (q0..q1).map(deg).max().unwrap();
            pack(&v, n2, q0, q1, &mut wk.p);
            cheb_filter(lap, &mut wk, m, a, BUP, al);
            for l in 0..q1 - q0 { unpack(&wk.p, l, &mut v[(q0 + l) * n2..(q0 + l + 1) * n2]); }
        }
        let t_filter = tf.elapsed().as_secs_f64();
        let tf = Instant::now();
        orth_block(&mut v, &mut w, nlock, k, n2, &mut rng);
        let t_orth = tf.elapsed().as_secs_f64();
        let tf = Instant::now();
        rayleigh_ritz(lap, &mut wk, &mut v, &mut w, nlock, k, &mut theta);
        let t_rr = tf.elapsed().as_secs_f64();
        let tf = Instant::now();
        residuals(lap, &mut wk, &v, nlock, k, &theta, &mut res);
        let t_res = tf.elapsed().as_secs_f64();
        if verbose { eprintln!("    filter {t_filter:.2}s orth {t_orth:.2}s rr {t_rr:.2}s res {t_res:.2}s"); }
        while nlock < k && res[nlock] < TOL_LOCK { nlock += 1; }
        if verbose {
            eprintln!("  it {iter:3} k {k} locked {nlock:4} a {a:.6} th0 {:.6} res[nlock] {:.2e} mv {} t {:.1}s",
                      theta[0], if nlock < k { res[nlock] } else { 0.0 }, lap.mv.get() * LN, t0.elapsed().as_secs_f64());
        }
        if nlock >= target {
            let mut lk: Vec<f64> = theta[..nlock].to_vec();
            lk.sort_by(|x, y| x.partial_cmp(y).unwrap());
            let amin = theta[nlock..k].iter().cloned().fold(f64::INFINITY, f64::min);
            if amin > lk[nv - 1] { break; }
        }
    }
    // Lowest nv of the converged set.
    let mut idx: Vec<usize> = (0..nlock).collect();
    idx.sort_by(|&i, &j| theta[i].partial_cmp(&theta[j]).unwrap().then(i.cmp(&j)));
    let extra: Vec<f64> = idx[nv..target.max(nv)].iter().map(|&i| theta[i]).collect();
    let mut out = vec![0.0; nv * n2];
    for (j, &i) in idx[..nv].iter().enumerate() { out[j * n2..(j + 1) * n2].copy_from_slice(&v[i * n2..(i + 1) * n2]); }
    drop(v);
    orth_block(&mut out, &mut w, 0, nv, n2, &mut rng); // returns at once if already orthonormal to 1e-14
    // Fixed phase: largest-magnitude component real and positive (first index on ties).
    for j in 0..nv {
        let col = &mut out[j * n2..(j + 1) * n2];
        let (mut best, mut bi) = (-1.0, 0);
        for p in (0..n2).step_by(2) {
            let m = col[p] * col[p] + col[p + 1] * col[p + 1];
            if m > best { best = m; bi = p; }
        }
        let a = best.sqrt();
        let ph = [col[bi] / a, -col[bi + 1] / a];
        for p in (0..n2).step_by(2) {
            let z = cmul([col[p], col[p + 1]], ph);
            col[p] = z[0];
            col[p + 1] = z[1];
        }
        col[bi + 1] = 0.0;
    }
    // Final Rayleigh quotients, residuals and orthonormality of the delivered vectors.
    apply_cols(lap, &mut wk, &out, 0, nv, &mut w);
    let mut evals = vec![0.0; nv];
    let mut rs = vec![0.0; nv];
    for j in 0..nv {
        let (x, y) = (&out[j * n2..(j + 1) * n2], &w[j * n2..(j + 1) * n2]);
        let th: f64 = x.iter().zip(y).map(|(a, b)| a * b).sum();
        evals[j] = th;
        rs[j] = x.iter().zip(y).map(|(a, b)| (b - th * a) * (b - th * a)).sum::<f64>().sqrt();
    }
    let g = gram(&out, nv, &out, nv, n2, true);
    let mut ortho = 0.0f64;
    for i in 0..nv { for j in 0..nv {
        let t = if i == j { [g[i * nv + j][0] - 1.0, g[i * nv + j][1]] } else { g[i * nv + j] };
        ortho = ortho.max(cabs2(t).sqrt());
    }}
    SliceResult { evals, res: rs, vecs: out, extra, iters: iter, matvecs: lap.mv.get() * LN, ortho, secs: t0.elapsed().as_secs_f64() }
}

fn env_or<T: std::str::FromStr>(name: &str, def: T) -> T {
    std::env::var(name).ok().map(|s| s.parse().ok().expect("bad env value")).unwrap_or(def)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() >= 2 && args[1] == "--selftest" {
        selftest();
        return;
    }
    if args.len() == 6 && args[1] == "--slice" {
        // Diagnostic: one slice, verbose iteration log. laph --slice <config> <n> <N_v> <t>
        let n: usize = args[3].parse().unwrap();
        let nv: usize = args[4].parse().unwrap();
        let t: usize = args[5].parse().unwrap();
        let gf = GaugeField::from_openqcd_file(std::path::Path::new(&args[2]), false).unwrap();
        let geo = Geo::new(n);
        let ts = Instant::now();
        let links = ape(&extract_slice(&gf, t, n), &geo, env_or("LAPH_APE_STEPS", 20), env_or("LAPH_APE_ALPHA", 0.5));
        eprintln!("smear {:.2}s", ts.elapsed().as_secs_f64());
        let lap = Lap::new(&links, &geo);
        let r = solve(&lap, nv, 0x1A9E_5EED_0000 + t as u64, true);
        eprintln!("solve {:.1}s it {} mv {} lam0 {:.10} lam{} {:.10} maxres {:.2e} ortho {:.2e} guard {:?}", r.secs, r.iters, r.matvecs,
                  r.evals[0], nv - 1, r.evals[nv - 1], r.res.iter().cloned().fold(0.0, f64::max), r.ortho, r.extra);
        return;
    }
    if args.len() < 5 || args.len() > 6 {
        eprintln!("usage: laph <config> <n> <N_v> <output basis> [threads]\n       laph --selftest");
        std::process::exit(2);
    }
    let n: usize = args[2].parse().unwrap();
    let nv: usize = args[3].parse().unwrap();
    let threads: usize = args.get(5).map(|s| s.parse().unwrap()).unwrap_or(8);
    assert!((1..=16).contains(&threads), "threads must be 1..=16");
    assert!(matches!(n, 8 | 16 | 24), "n must be 8, 16 or 24");
    let steps: usize = env_or("LAPH_APE_STEPS", 20);
    let alpha: f64 = env_or("LAPH_APE_ALPHA", 0.5);
    let t_start = Instant::now();
    let gf = GaugeField::from_openqcd_file(std::path::Path::new(&args[1]), false).expect("cannot read configuration");
    assert_eq!(gf.lat.dims, [2 * n, n, n, n], "configuration is not {}x{n}^3", 2 * n);
    let lt = 2 * n;
    let geo = Geo::new(n);
    let nn = 3 * geo.vol;
    assert!(nv >= 1 && nv + EXTRA <= nn);
    eprintln!("laph: {} T={lt} L={n} N_v={nv} APE steps={steps} alpha={alpha} threads={threads} plaq={:.12}",
              args[1], gf.avg_plaquette());
    let slice_bytes = (nv * nn * 16) as u64;
    let file = std::fs::File::create(&args[4]).expect("cannot create output");
    file.set_len(slice_bytes * lt as u64).unwrap();
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<Option<(Vec<f64>, Vec<f64>, Vec<f64>, f64)>>> = Mutex::new(vec![None; lt]);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| loop {
                let t = next.fetch_add(1, Ordering::SeqCst);
                if t >= lt { break; }
                let ts = Instant::now();
                let links = ape(&extract_slice(&gf, t, n), &geo, steps, alpha);
                let tsm = ts.elapsed().as_secs_f64();
                let lap = Lap::new(&links, &geo);
                let r = solve(&lap, nv, 0x1A9E_5EED_0000 + t as u64, false);
                assert!(r.vecs.iter().all(|x| x.is_finite()));
                let mut bytes = Vec::with_capacity(r.vecs.len() * 8);
                for x in &r.vecs { bytes.extend_from_slice(&x.to_le_bytes()); }
                file.write_all_at(&bytes, slice_bytes * t as u64).unwrap();
                let maxres = r.res.iter().cloned().fold(0.0, f64::max);
                eprintln!("t {t:2}: smear {tsm:.1}s solve {:.1}s it {} mv {} lam[0] {:.8} lam[{}] {:.8} lam[{}] {:.8} maxres {maxres:.2e} ortho {:.2e}",
                          r.secs, r.iters, r.matvecs, r.evals[0], nv - 1, r.evals[nv - 1],
                          nv - 1 + r.extra.len(), r.extra.last().copied().unwrap_or(f64::NAN), r.ortho);
                assert!(maxres <= 1e-8 && r.ortho <= 1e-12, "slice {t} failed acceptance");
                results.lock().unwrap()[t] = Some((r.evals, r.res, r.extra, r.ortho));
            });
        }
    });
    file.sync_all().unwrap();
    let results = results.into_inner().unwrap();
    let mut txt = String::new();
    let (mut lo, mut hi, mut mr, mut mo) = (f64::INFINITY, 0.0f64, 0.0f64, 0.0f64);
    for (t, r) in results.iter().enumerate() {
        let (ev, rs, _, o) = r.as_ref().unwrap();
        for i in 0..nv {
            txt.push_str(&format!("{t} {i} {:.17e} {:.3e}\n", ev[i], rs[i]));
            mr = mr.max(rs[i]);
        }
        lo = lo.min(ev[0]);
        hi = hi.max(ev[nv - 1]);
        mo = mo.max(*o);
    }
    std::fs::write(format!("{}.evals", args[4]), txt).unwrap();
    let mut gtxt = String::new();
    for (t, r) in results.iter().enumerate() {
        let (ev, _, ex, _) = r.as_ref().unwrap();
        gtxt.push_str(&format!("{t} lam[{}]={:.12} guard:", nv - 1, ev[nv - 1]));
        for x in ex { gtxt.push_str(&format!(" {x:.12}")); }
        gtxt.push('\n');
    }
    std::fs::write(format!("{}.guard", args[4]), gtxt).unwrap();
    eprintln!("laph done: {} slices, lowest eigenvalue {lo:.10}, highest delivered {hi:.10}, max residual {mr:.2e}, max ortho {mo:.2e}, wall {:.1}s",
              lt, t_start.elapsed().as_secs_f64());
}

// ---------------------------------------------------------------- self tests
fn rand_m3(rng: &mut Rng, eps: f64) -> M3 {
    let mut w = ID3;
    for e in &mut w { e[0] += eps * rng.sym(); e[1] += eps * rng.sym(); }
    w
}
fn mdiff(a: &M3, b: &M3) -> f64 { (0..9).map(|e| cabs2(csub(a[e], b[e]))).sum::<f64>().sqrt() }
fn unit_err(x: &M3) -> f64 {
    let p = mdag_mul(x, x);
    let d = mdet(x);
    mdiff(&p, &ID3).max(cabs2(csub(d, [1.0, 0.0])).sqrt())
}
fn report(name: &str, val: f64, tol: f64, fails: &mut usize) {
    let ok = val <= tol;
    if !ok { *fails += 1; }
    println!("{} {name}: {val:.3e} (tol {tol:.0e})", if ok { "PASS" } else { "FAIL" });
}
fn free_spectrum(n: usize) -> Vec<f64> {
    let mut ev = Vec::new();
    for a in 0..n { for b in 0..n { for c in 0..n {
        let s = |k: usize| (std::f64::consts::PI * k as f64 / n as f64).sin().powi(2);
        let l = 4.0 * (s(a) + s(b) + s(c));
        for _ in 0..3 { ev.push(l); }
    }}}
    ev.sort_by(|x, y| x.partial_cmp(y).unwrap());
    ev
}

fn selftest() {
    let mut fails = 0;
    let mut rng = Rng(12345);
    // 1. Site mapping used by projection.cu / bridge.rs cpu_source versus bismuth's Lattice.
    let mut bad = 0usize;
    for n in [8usize, 16, 24] {
        let lat = Lattice::new([2 * n, n, n, n]);
        for t in 0..2 * n { for x in 0..n { for y in 0..n { for z in 0..n {
            let site = (((t * n + z) * n + y) * n + x) / 2 + ((t + x + y + z) & 1) * lat.half;
            if lat.eo_of_lex[Lattice::lex_of(lat.dims, [t, x, y, z])] != site { bad += 1; }
        }}}}
    }
    report("mapping: consumer site formula == Lattice eo index (n=8,16,24)", bad as f64, 0.0, &mut fails);
    // 2. Neighbour tables versus GaugeField::step, and link extraction versus GaugeField::link.
    let n = 8;
    let gf = GaugeField::thermalized(Lattice::new([2 * n, n, n, n]), 5.8, 3, 777);
    let geo = Geo::new(n);
    let mut bad = 0usize;
    let mut lerr = 0.0f64;
    for t in [0usize, 5, 15] {
        let links = extract_slice(&gf, t, n);
        for x in 0..n { for y in 0..n { for z in 0..n {
            let s = (x * n + y) * n + z;
            let id = gf.lat.eo_of_lex[Lattice::lex_of(gf.lat.dims, [t, x, y, z])];
            for k in 0..3 {
                for (fw, tab) in [(true, &geo.fwd), (false, &geo.bwd)] {
                    let nb = tab[s][k] as usize;
                    let (nx, ny, nz) = (nb / (n * n), (nb / n) % n, nb % n);
                    if gf.step(id, k + 1, fw) != gf.lat.eo_of_lex[Lattice::lex_of(gf.lat.dims, [t, nx, ny, nz])] { bad += 1; }
                }
                let u = gf.link(id, k + 1);
                for a in 0..3 { for b in 0..3 { lerr = lerr.max(cabs2(csub(u[a][b], links[s * 3 + k][a * 3 + b]))); } }
            }
        }}}
    }
    report("geometry: neighbour tables == GaugeField::step", bad as f64, 0.0, &mut fails);
    report("geometry: extracted links == GaugeField::link", lerr, 0.0, &mut fails);
    // 3. Dense kernels against naive sums.
    let n2 = 6 * 64;
    let (na, nb) = (13, 7);
    let a: Vec<f64> = (0..na * n2).map(|_| rng.sym()).collect();
    let b: Vec<f64> = (0..nb * n2).map(|_| rng.sym()).collect();
    let g = gram(&a, na, &b, nb, n2, false);
    let mut err = 0.0f64;
    for i in 0..na { for j in 0..nb {
        let mut s = [0.0; 2];
        for p in (0..n2).step_by(2) { s = cadd(s, cmul(conj([a[i * n2 + p], a[i * n2 + p + 1]]), [b[j * n2 + p], b[j * n2 + p + 1]])); }
        err = err.max(cabs2(csub(s, g[i * nb + j])).sqrt());
    }}
    report("kernel: gram vs naive", err, 1e-12, &mut fails);
    let gh = gram(&a, na, &a, na, n2, true);
    let gf_ = gram(&a, na, &a, na, n2, false);
    report("kernel: hermitian gram vs full", gh.iter().zip(&gf_).map(|(x, y)| cabs2(csub(*x, *y)).sqrt()).fold(0.0, f64::max), 1e-12, &mut fails);
    let q: Vec<C> = (0..na * nb).map(|_| [rng.sym(), rng.sym()]).collect();
    let mut y = vec![0.0; nb * n2];
    gemm_nn(&a, na, &q, nb, &mut y, false, n2);
    let mut err = 0.0f64;
    for j in 0..nb { for p in (0..n2).step_by(2) {
        let mut s = [0.0; 2];
        for i in 0..na { s = cadd(s, cmul([a[i * n2 + p], a[i * n2 + p + 1]], q[i * nb + j])); }
        err = err.max(cabs2(csub(s, [y[j * n2 + p], y[j * n2 + p + 1]])).sqrt());
    }}
    report("kernel: gemm_nn vs naive", err, 1e-12, &mut fails);
    // 4. Hermitian eigensolver, including exact degeneracies.
    for (k, degen) in [(57usize, false), (40, true), (1, false), (2, false)] {
        let mut h = vec![[0.0; 2]; k * k];
        if degen {
            let u: Vec<C> = (0..k * k).map(|_| [rng.sym(), rng.sym()]).collect();
            let mut uq = u.clone();
            // orthonormalise rows of u by MGS -> unitary, then H = U^+ D U with repeated D entries
            for i in 0..k {
                for j in 0..i {
                    let mut s = [0.0; 2];
                    for c in 0..k { s = cadd(s, cmul(conj(uq[j * k + c]), uq[i * k + c])); }
                    for c in 0..k { uq[i * k + c] = csub(uq[i * k + c], cmul(s, uq[j * k + c])); }
                }
                let nr = (0..k).map(|c| cabs2(uq[i * k + c])).sum::<f64>().sqrt();
                for c in 0..k { uq[i * k + c] = [uq[i * k + c][0] / nr, uq[i * k + c][1] / nr]; }
            }
            for r in 0..k { for c in 0..k {
                let mut s = [0.0; 2];
                for m in 0..k { let dm = (m / 5) as f64; s = cadd(s, cmul(conj(uq[m * k + r]), [dm * uq[m * k + c][0], dm * uq[m * k + c][1]])); }
                h[r * k + c] = s;
            }}
        } else {
            for r in 0..k { for c in 0..=r {
                let z = if r == c { [rng.sym(), 0.0] } else { [rng.sym(), rng.sym()] };
                h[r * k + c] = z;
                h[c * k + r] = conj(z);
            }}
        }
        let (ev, yv) = heev(&h, k);
        let (mut rerr, mut oerr) = (0.0f64, 0.0f64);
        for c in 0..k {
            for r in 0..k {
                let mut s = [0.0; 2];
                for m in 0..k { s = cadd(s, cmul(h[r * k + m], yv[m * k + c])); }
                rerr = rerr.max(cabs2(csub(s, [ev[c] * yv[r * k + c][0], ev[c] * yv[r * k + c][1]])).sqrt());
            }
            for c2 in 0..k {
                let mut s = [0.0; 2];
                for m in 0..k { s = cadd(s, cmul(conj(yv[m * k + c]), yv[m * k + c2])); }
                if c == c2 { s[0] -= 1.0; }
                oerr = oerr.max(cabs2(s).sqrt());
            }
        }
        let sorted = ev.windows(2).all(|w| w[0] <= w[1]);
        report(&format!("heev k={k} degenerate={degen}: residual"), rerr, 1e-12, &mut fails);
        report(&format!("heev k={k} degenerate={degen}: orthonormality"), oerr, 1e-13, &mut fails);
        report(&format!("heev k={k}: ascending"), if sorted { 0.0 } else { 1.0 }, 0.0, &mut fails);
    }
    // 5. SU(3) projection: unitarity, det = 1, stationarity, maximality, identity on SU(3), scale invariance.
    let (mut ue, mut st, mut mx, mut idn, mut sc, mut maxsw) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize);
    for trial in 0..2000 {
        let eps = if trial < 1000 { 0.3 } else { 1.5 };
        let w = rand_m3(&mut rng, eps);
        let (x, sw) = proj_su3_count(&w);
        maxsw = maxsw.max(sw);
        ue = ue.max(unit_err(&x));
        let m = mdag_mul(&x, &w);
        let mut ah = ZERO3;
        for i in 0..3 { for j in 0..3 { ah[i * 3 + j] = csub(m[i * 3 + j], conj(m[j * 3 + i])); } }
        let tr = cadd(cadd(ah[0], ah[4]), ah[8]);
        for i in 0..3 { ah[i * 4] = csub(ah[i * 4], [tr[0] / 3.0, tr[1] / 3.0]); }
        st = st.max(mdiff(&ah, &ZERO3) / mdiff(&w, &ZERO3));
        let f0 = (0..3).map(|i| m[i * 4][0]).sum::<f64>();
        for _ in 0..5 {
            let g = proj_su3(&rand_m3(&mut rng, 0.05));
            let xg = mmul(&g, &x);
            let m2 = mdag_mul(&xg, &w);
            let f1 = (0..3).map(|i| m2[i * 4][0]).sum::<f64>();
            mx = mx.max(f1 - f0);
        }
        let ws = w.map(|z| [3.7 * z[0], 3.7 * z[1]]);
        sc = sc.max(mdiff(&proj_su3(&ws), &x));
        idn = idn.max(mdiff(&proj_su3(&x), &x));
    }
    report("proj: unitarity and det = 1", ue, 1e-14, &mut fails);
    report("proj: stationarity |traceless antiherm(X^+ W)|/|W|", st, 1e-13, &mut fails);
    report("proj: no random SU(3) neighbour improves Re tr(X^+ W)", mx.max(0.0), 1e-13, &mut fails);
    report("proj: Proj(X) = X for X in SU(3)", idn, 1e-14, &mut fails);
    report("proj: Proj(3.7 W) = Proj(W)", sc, 1e-13, &mut fails);
    println!("info proj: max CM sweeps {maxsw}");
    // 6. APE smearing: alpha = 0 identity, unitarity, gauge covariance.
    let t = 5;
    let links = extract_slice(&gf, t, n);
    let s0 = ape(&links, &geo, 20, 0.0);
    report("ape: alpha = 0 (20 steps) is the identity", links.iter().zip(&s0).map(|(a, b)| mdiff(a, b)).fold(0.0, f64::max), 1e-14, &mut fails);
    let sm = ape(&links, &geo, 20, 0.5);
    report("ape: smeared links unitary with det 1", sm.iter().map(unit_err).fold(0.0, f64::max), 1e-13, &mut fails);
    let gt = random_gauge_transform(gf.lat.vol, 4242);
    let gf2 = gf.gauge_transform(&gt);
    let sm2 = ape(&extract_slice(&gf2, t, n), &geo, 20, 0.5);
    let mut cov = 0.0f64;
    let gsite = |s: usize| -> M3 {
        let (x, y, z) = (s / (n * n), (s / n) % n, s % n);
        let u = gt[gf.lat.eo_of_lex[Lattice::lex_of(gf.lat.dims, [t, x, y, z])]];
        [u[0][0], u[0][1], u[0][2], u[1][0], u[1][1], u[1][2], u[2][0], u[2][1], u[2][2]]
    };
    for s in 0..geo.vol { for k in 0..3 {
        let expect = mmul_dag(&mmul(&gsite(s), &sm[s * 3 + k]), &gsite(geo.fwd[s][k] as usize));
        cov = cov.max(mdiff(&expect, &sm2[s * 3 + k]));
    }}
    report("ape: gauge covariance smear(g U) = g smear(U)", cov, 1e-12, &mut fails);
    // 7. Free field: spectrum 4 sum sin^2(pi k / L), x3 colours.
    let unit = vec![ID3; geo.vol * 3];
    let lap = Lap::new(&unit, &geo);
    let r = solve(&lap, 200, 99, false);
    let fs = free_spectrum(n);
    report("free field 8^3: 200 eigenvalues vs analytic", r.evals.iter().zip(&fs).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max), 1e-10, &mut fails);
    report("free field 8^3: max residual", r.res.iter().cloned().fold(0.0, f64::max), 1e-10, &mut fails);
    // 8. Gauge invariance of the smeared spectrum (thermalised 8^3 slice).
    let lap1 = Lap::new(&sm, &geo);
    let r1 = solve(&lap1, 200, 5, false);
    let lap2 = Lap::new(&sm2, &geo);
    let r2 = solve(&lap2, 200, 6, false);
    report("gauge invariance: max |dlambda| over 200", r1.evals.iter().zip(&r2.evals).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max), 1e-10, &mut fails);
    report("smeared 8^3: max residual", r1.res.iter().cloned().fold(0.0, f64::max), 1e-10, &mut fails);
    report("smeared 8^3: orthonormality", r1.ortho, 1e-13, &mut fails);
    println!("info smeared 8^3 slice {t}: lambda[0] {:.10} lambda[199] {:.10} guard {:?}", r1.evals[0], r1.evals[199], r1.extra);
    // 9. End-to-end mapping: embed unsmeared-slice eigenvectors in 4D with the consumer site formula and apply
    //    the spatial Laplacian built from GaugeField::step / GaugeField::link on the full lattice.
    let lap0 = Lap::new(&links, &geo);
    let r0 = solve(&lap0, 20, 7, false);
    let half = gf.lat.half;
    let mut worst = 0.0f64;
    for j in 0..20 {
        let col = &r0.vecs[j * 6 * geo.vol..(j + 1) * 6 * geo.vol];
        let mut f = vec![[[0.0f64; 2]; 3]; gf.lat.vol];
        for x in 0..n { for y in 0..n { for z in 0..n {
            let xyz = (x * n + y) * n + z;
            let site = (((t * n + z) * n + y) * n + x) / 2 + ((t + x + y + z) & 1) * half;
            for c in 0..3 { f[site][c] = [col[(xyz * 3 + c) * 2], col[(xyz * 3 + c) * 2 + 1]]; }
        }}}
        let mut err = 0.0;
        for id in 0..gf.lat.vol {
            let mut o = [[0.0; 2]; 3];
            for c in 0..3 { o[c] = [6.0 * f[id][c][0], 6.0 * f[id][c][1]]; }
            for mu in 1..4 {
                let (fw, bw) = (gf.step(id, mu, true), gf.step(id, mu, false));
                let (u, ub) = (gf.link(id, mu), gf.link(bw, mu));
                for a in 0..3 { for b in 0..3 {
                    o[a] = csub(o[a], cmul(u[a][b], f[fw][b]));
                    o[a] = csub(o[a], cmul(conj(ub[b][a]), f[bw][b]));
                }}
            }
            for c in 0..3 { err += cabs2(csub(o[c], [r0.evals[j] * f[id][c][0], r0.evals[j] * f[id][c][1]])); }
        }
        worst = worst.max(err.sqrt());
    }
    report("end-to-end: 4D spatial Laplacian on embedded vectors (unsmeared), max residual", worst, 1e-10, &mut fails);
    println!("selftest: {} failure(s)", fails);
    if fails > 0 { std::process::exit(1); }
}
