use bismuth::dirac::{Lattice, GaugeField};
fn main() {
 let gf=GaugeField::thermalized(Lattice::new([48,24,24,24]),5.8,12,0x5017);
 for (open,path) in [(false,"Em1Per_n1"),(true,"Em1Opn_n1")] {
    println!("{path} {:.16}",gf.openqcd_plaq(open)/3.);
    gf.to_openqcd_file(std::path::Path::new(path),open).unwrap();
 }
}
