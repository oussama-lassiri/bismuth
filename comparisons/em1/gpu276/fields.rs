use bismuth::dirac::{GaugeField, Lattice};
use std::path::Path;

fn main() {
    let cases = match std::env::args().nth(1).as_deref() {
        Some("local") => vec![(8, 0x526600), (8, 0x527601), (8, 0x527602)],
        None => vec![(24, 0x526601), (24, 0x527611), (24, 0x527612)],
        _ => panic!("expected local or no arguments"),
    };
    for (n, seed) in cases {
        let lat = Lattice::new([2 * n, n, n, n]);
        for (i, &id) in lat.eo_of_lex.iter().enumerate() {
            let [t, x, y, z] = Lattice::coords_of(lat.dims, i);
            let q = (((t * n + z) * n + y) * n + x) / 2 + ((t + x + y + z) & 1) * lat.half;
            assert_eq!(id, q);
            assert_eq!(lat.lex_of_eo[id], i);
        }
        let name = format!("0x{seed:x}");
        let gauge = GaugeField::thermalized(lat, 5.8, 12, seed);
        gauge.to_openqcd_file(Path::new(&name), false).unwrap();
        println!("{name} plaquette={:.14}", gauge.avg_plaquette());
    }
}
