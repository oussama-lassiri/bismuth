//! Test-configuration helper (uses bismuth's openQCD writer):
//!   mkconf unit <n> <out>                 unit gauge field, T = 2n
//!   mkconf thermal <n> <seed> <out>       GaugeField::thermalized(beta 5.8, 12 sweeps), as dev/w16/base/fields.rs
//!   mkconf gauge <in> <seed> <out>        random local gauge transformation of <in> (GaugeField::gauge_transform)
use bismuth::dirac::gauge::random_gauge_transform;
use bismuth::dirac::{GaugeField, Lattice};
use std::path::Path;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let gf = match a[1].as_str() {
        "unit" => { let n: usize = a[2].parse().unwrap(); GaugeField::unit(Lattice::new([2 * n, n, n, n])) }
        "thermal" => {
            let n: usize = a[2].parse().unwrap();
            GaugeField::thermalized(Lattice::new([2 * n, n, n, n]), 5.8, 12, a[3].parse().unwrap())
        }
        "gauge" => {
            let g = GaugeField::from_openqcd_file(Path::new(&a[2]), false).unwrap();
            let tr = random_gauge_transform(g.lat.vol, a[3].parse().unwrap());
            g.gauge_transform(&tr)
        }
        _ => panic!("mode"),
    };
    gf.to_openqcd_file(Path::new(a.last().unwrap()), false).unwrap();
    println!("{} plaquette {:.14}", a.last().unwrap(), gf.avg_plaquette());
}
