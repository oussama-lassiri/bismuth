// Periodic gauge, antiperiodic time, untwisted Wilson-clover convention. Caller must bind both
// keys to a validated field, basis (including phases), action and layout.
type Complex = [f64; 2];
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct BlockKey {
    pub context: [u8; 32],
    pub mass_bits: u64,
    pub start: usize,
    pub sink: usize,
    pub vectors: usize,
}

pub fn reverse(src: BlockKey, dst: BlockKey, data: &[Complex]) -> Option<Vec<Complex>> {
    let swapped = BlockKey {
        start: src.sink,
        sink: src.start,
        ..src
    };
    let n = src.vectors.checked_mul(4)?;
    if swapped != dst
        || n == 0
        || !f64::from_bits(src.mass_bits).is_finite()
        || data.len() != n.checked_mul(n)?
        || data.iter().flatten().any(|a| !a.is_finite())
    {
        return None;
    }
    let mut result = vec![[0.; 2]; data.len()];
    for col in 0..n {
        for row in 0..n {
            let [re, im] = data[row * n + col];
            let sign = if (col < n / 2) == (row < n / 2) {
                1.
            } else {
                -1.
            };
            result[col * n + row] = [sign * re, -sign * im];
        }
    }
    Some(result)
}

fn read(t: usize) -> Vec<Complex> {
    let bytes = std::fs::read(format!("start{t}.block")).unwrap();
    assert_eq!(bytes.len(), 800 * 800 * 16);
    bytes
        .chunks_exact(16)
        .map(|p| {
            [
                f64::from_le_bytes(p[..8].try_into().unwrap()),
                f64::from_le_bytes(p[8..].try_into().unwrap()),
            ]
        })
        .collect()
}
fn main() {
    let digest = std::env::args().nth(1).expect("context digest");
    assert_eq!(digest.len(), 64);
    let context =
        std::array::from_fn(|i| u8::from_str_radix(&digest[2 * i..2 * i + 2], 16).unwrap());
    for start in [7, 8] {
        let a = BlockKey {
            context,
            mass_bits: (-0.33_f64).to_bits(),
            start,
            sink: 15 - start,
            vectors: 200,
        };
        let b = BlockKey {
            start: a.sink,
            sink: start,
            ..a
        };
        let got = reverse(a, b, &read(start)).unwrap();
        let other = read(b.start);
        let mut worst = 0_f64;
        for (x, y) in got.chunks_exact(800).zip(other.chunks_exact(800)) {
            let (mut diff, mut scale) = (0_f64, 0_f64);
            for (p, q) in x.iter().flatten().zip(y.iter().flatten()) {
                diff = diff.hypot(p - q);
                scale = scale.hypot(*q);
            }
            assert!(scale.is_finite() && diff.is_finite() && diff <= 1e-8 * scale);
            if scale > 0. {
                worst = worst.max(diff / scale);
            }
        }
        println!("REVERSE start={start} columns=800 worst={worst:.9e} context={digest}");
    }
}
#[test]
fn involution_and_guard() {
    let a = BlockKey {
        context: [1; 32],
        mass_bits: 0,
        start: 1,
        sink: 2,
        vectors: 1,
    };
    #[rustfmt::skip]
    let b = BlockKey {start: 2, sink: 1, ..a};
    let mut x = vec![[0., 0.]; 16];
    x[2] = [1., 2.];
    let y = reverse(a, b, &x).unwrap();
    assert_eq!(y[8], [-1., 2.]);
    assert_eq!(reverse(b, a, &y).unwrap(), x);
    for bad in [
        a,
        BlockKey { mass_bits: 1, ..b },
        BlockKey {
            context: [0; 32],
            ..b
        },
    ] {
        assert!(reverse(a, bad, &x).is_none());
    }
    assert!(reverse(a, b, &x[..15]).is_none());
    x[0][1] = f64::NAN;
    assert!(reverse(a, b, &x).is_none());
}
