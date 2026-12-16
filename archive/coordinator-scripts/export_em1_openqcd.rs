extern crate bismuth;
use bismuth::dirac::{GaugeField, Lattice};
use std::path::Path;

fn main() {
    std::fs::create_dir_all("/tmp/openqcd-check/cnfg").unwrap();
    let gf = GaugeField::thermalized(Lattice::new([48, 24, 24, 24]), 5.8, 12, 0x5017);
    let p_per = gf.openqcd_plaq(false);
    let p_opn = gf.openqcd_plaq(true);
    println!("Em1 generated: avg_plaq={:.6}, openqcd_plaq(bc3)={:.12}, openqcd_plaq(bc0)={:.12}", gf.avg_plaquette(), p_per, p_opn);

    let p3 = Path::new("/tmp/openqcd-check/cnfg/Em1Per_n1");
    let p0 = Path::new("/tmp/openqcd-check/cnfg/Em1Opn_n1");
    gf.to_openqcd_file(p3, false).unwrap();
    gf.to_openqcd_file(p0, true).unwrap();

    // Round-trip verify on smaller 8x4^3 first + Em1 plaq check
    let gf3 = GaugeField::from_openqcd_file(p3, false).unwrap();
    assert!((gf3.openqcd_plaq(false) - p_per).abs() < 1e-14);
    let gf0 = GaugeField::from_openqcd_file(p0, true).unwrap();
    assert!((gf0.openqcd_plaq(true) - p_opn).abs() < 1e-14);
    println!("Bismuth round-trip PASS for both bc=3 and bc=0! File size = {} bytes", std::fs::metadata(p3).unwrap().len());
}
