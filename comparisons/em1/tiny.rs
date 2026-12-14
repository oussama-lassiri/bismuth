//! Evaluate small sources without squaring subnormals.
use bismuth::dirac::{GaugeField,Lattice,op::{DiracOp,Spinor},solver::{true_rel_residual,solve_mrhs_bicgstab,solve_single_bicgstab,solve_fgmres_precond}};
fn scaled(x:&[Spinor],factor:f64)->Vec<Spinor>{
    let mut y=x.to_vec();
    for z in y.iter_mut().flatten().flatten().flatten(){*z*=factor;}
    y
}
fn main(){
    let lat=Lattice::new([4;4]);
    for (mass,seed) in [(0.15,0x68a1),(-0.33,0x227e)] {
        let gf=GaugeField::thermalized(lat.clone(),5.8,3,seed);
        let op=DiracOp::new(&gf,mass,1.769);
        let zero=vec![[[[0.;2];3];4];lat.vol];
        for bits in [0u64,1,10,39,42,44,49,50,51,52] {
            let mut b=zero.clone();
            b[1][2][0]=[f64::from_bits(1<<bits),0.];
            let base=true_rel_residual(&op,&zero,&b);
            let one=solve_single_bicgstab(&op,&b,1e-10,500);
            let (mut xs,m)=solve_mrhs_bicgstab(&op,&[b.clone(),zero.clone()],1e-10,500);
            assert_eq!(xs.pop().unwrap(),zero);
            let gm=solve_fgmres_precond(&op,&b,24,1e-10,500,|a,z|z.copy_from_slice(a));
            for (method,(x,st)) in [("single",one),("multi",(xs.pop().unwrap(),m)),("fgmres",gm)] {
                let c=1./f64::MIN_POSITIVE;
                let check=true_rel_residual(&op,&scaled(&x,c),&scaled(&b,c));
                println!("{mass},{bits},{method},{base},{},{},{check}",st.converged,st.max_true_rel_res);
            }
        }
    }
}
