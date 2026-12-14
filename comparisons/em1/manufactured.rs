use bismuth::dirac::{BoundaryCond, GaugeField, Lattice, gauge::Rng,
    op::{DiracOp, Spinor}, solver::{solve_mrhs_bicgstab,true_rel_residual}};
use std::time::Instant;

fn main() {
    let n=std::env::args().nth(1).unwrap().parse::<usize>().unwrap();
    let lat=Lattice::new([8,6,6,6]);
    let mut rng=Rng(0x371ce493);
    for (open,mass) in [(false,0.15),(true,-0.33)] {
        let gf=GaugeField::thermalized(lat.clone(),5.8,12,rng.next_u64());
        let op=DiracOp::new_with_bc(&gf,mass,1.769,if open {BoundaryCond::Open} else {BoundaryCond::AntiPeriodic});
        let mut x=vec![vec![[[[0.;2];3];4];lat.vol];n];
        let mut b=x.clone();
        for r in 0..n {
            for lex in 0..lat.vol {
                if open && !(1..7).contains(&(lex/216)) {continue}
                let z:&mut Spinor=&mut x[r][lat.eo_of_lex[lex]];
                for v in z.iter_mut().flatten().flatten() { *v=rng.sym(); }
            }
            op.apply_full(&x[r],&mut b[r]);
        }
        let start=Instant::now();
        let (got,stats)=solve_mrhs_bicgstab(&op,&b,1e-10,1500);
        let ms=start.elapsed().as_secs_f64()*1000.;
        let mut worst=0f64;
        for r in 0..n {
            assert!(true_rel_residual(&op,&got[r],&b[r])<=1e-10);
            let mut err=0.; let mut norm=0.;
            for (&u,&v) in got[r].iter().flatten().flatten().flatten().zip(x[r].iter().flatten().flatten().flatten()) {
                err+=(u-v)*(u-v); norm+=v*v;
            }
            let rel=(err/norm).sqrt();
            assert!(rel<=1e-9);
            worst=worst.max(rel);
        }
        println!("{n},{open},{mass},{ms:.3},{},{},{:.5e},{worst:.5e}",stats.inner_matvecs,stats.outer_restarts,stats.max_true_rel_res);
        assert!(stats.converged);
    }
}
