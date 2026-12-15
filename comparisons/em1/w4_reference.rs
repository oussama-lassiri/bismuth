//! Standalone correctness probe for the four-source Schur drafts.
//! Build with rustc --edition 2021 -O --extern bismuth=.../libbismuth.rlib
//! --test w4_reference.rs -o w4_reference and run with --test-threads=1.
use bismuth::dirac::{BoundaryCond, GaugeField, Lattice, mrhs::MrhsHalf, op::{DiracOp, Spinor}};

#[test]
fn check_four_lane_schur() {
    if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") { return }
    let mut cases = 0;
    let mut worst = 0.0f64;
    let mut state = 0xf14a_624b_733d_1b65u64;
    let mut sample = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 40) as f32 * (1.0 / 8388608.0) - 1.0
    };
    for (dims,seed) in [([6,4,4,4], 1927), ([8,6,6,4], 19117), ([10,4,6,8], 34373)] {
        let lat = Lattice::new(dims);
        let half = lat.half;
        let gf = GaugeField::thermalized(lat, 5.8, 4, seed);
        for bc in [BoundaryCond::AntiPeriodic, BoundaryCond::Open] {
            for mass in [-0.21, 0.15] {
                let op = DiracOp::new_with_bc(&gf, mass, 1.769, bc);
                for width in 1..=4 {
                    let mut x = MrhsHalf::<f32,4>::zeros(half);
                    let mut wide = MrhsHalf::<f32,8>::zeros(half);
                    for (narrow,full) in x.data.chunks_mut(4).zip(wide.data.chunks_mut(8)) {
                        for i in 0..width { narrow[i] = sample(); }
                        full[..4].copy_from_slice(narrow);
                        for y in &mut full[4..] { *y = sample(); }
                    }
                    let (mut y,mut t) = (MrhsHalf::zeros(half),MrhsHalf::zeros(half));
                    let (mut yw,mut tw) = (MrhsHalf::zeros(half),MrhsHalf::zeros(half));
                    op.apply_schur_f32_w4(&x, &mut y, &mut t);
                    op.apply_schur_f32_w8(&wide, &mut yw, &mut tw);
                    for (a,b) in [(&t.data,&tw.data),(&y.data,&yw.data)] {
                        for (v,w) in a.chunks_exact(4).zip(b.chunks_exact(8)) {
                            for i in 0..4 {
                                assert_eq!(v[i].to_bits(),w[i].to_bits());
                                if i>=width { assert_eq!(v[i],0.0); }
                            }
                        }
                    }
                    for lane in 0..width {
                        let zero: Spinor = [[[0.0;2];3];4];
                        let mut src = vec![zero;half];
                        for (site,s) in src.iter_mut().enumerate() {
                            for (k,v) in s.iter_mut().flatten().flatten().enumerate() {
                                *v = x.data[(site*24+k)*4+lane] as f64;
                            }
                        }
                        let (mut out, mut a, mut b) = (vec![zero;half], vec![zero;half], vec![zero;half]);
                        op.apply_schur_ee(&src,&mut out,&mut a,&mut b);
                        let (mut norm,mut err) = (0.,0.);
                        for (k,&v) in out.iter().flatten().flatten().flatten().enumerate() {
                            norm += v*v;
                            err += (v - y.data[k*4+lane] as f64).powi(2);
                        }
                        let rel = (err/norm).sqrt();
                        assert!(rel < 2e-6);
                        worst = worst.max(rel);
                        cases += 1;
                    }
                }
            }
        }
    }
    assert_eq!(cases,120);
    println!("scalar comparisons {cases}, worst relative norm {worst:e}");
}
