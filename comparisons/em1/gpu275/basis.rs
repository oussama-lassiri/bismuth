// One generated, orthonormal basis shared byte-for-byte by both programs.
use bismuth::dirac::{distill::DistillationBasis, Lattice};
use std::io::{BufWriter, Write};

fn main() {
    let n: usize = std::env::args().nth(1).unwrap().parse().unwrap();
    assert!(matches!(n, 8 | 16 | 24));
    let mut out = BufWriter::new(std::fs::File::create_new(format!("basis{n}")).unwrap());
    // Each pair of slices is independent. Join in time order; bound transient storage.
    for begin in (0..n).step_by(8) {
        std::thread::scope(|s| {
            let jobs: Vec<_> = (begin..begin + 8)
                .map(|pair| {
                    s.spawn(move || {
                        let lat = Lattice::new([2, n, n, n]);
                        DistillationBasis::random_orthonormal(&lat, 200, 0x26900 + pair as u64)
                    })
                })
                .collect();
            for job in jobs {
                for slice in job.join().unwrap().vecs {
                    for [re, im] in slice {
                        assert!(re.is_finite() && im.is_finite());
                        out.write_all(&re.to_le_bytes()).unwrap();
                        out.write_all(&im.to_le_bytes()).unwrap();
                    }
                }
            }
        });
    }
    out.flush().unwrap();
}
