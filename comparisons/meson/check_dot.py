"""Cross-check the private exact reduction against rational arithmetic."""
from fractions import Fraction
from pathlib import Path
import math
import random
import struct
import subprocess
import tempfile

source = Path('src/cholesky.rs').read_text().split('pub(crate) fn inverse_dot', 1)[1]
code = 'fn inverse_dot' + source.split('\n}', 1)[0] + r'''
}
fn main() {
    for s in std::io::stdin().lines() {
        let s = s.unwrap();
        let mut words = s.split_whitespace();
        let width = words.next().unwrap();
        let row: Vec<f64> = words.map(|w| f64::from_bits(w.parse().unwrap())).collect();
        let p = row[2..].chunks_exact(2);
        let got = if width == "64" {
            inverse_dot(p.map(|xy| (xy[0], xy[1])), row[0])
        } else {
            inverse_dot(p.map(|xy| (xy[0] as f32, xy[1] as f32)), row[0] as f32) as f32 as f64
        };
        assert_eq!(got, row[1], "{s}");
    }
}
'''
rng = random.Random(740297)
bits = lambda x: str(struct.unpack('Q', struct.pack('d', x))[0])
rows = []
for width, fmt, unit in [(64, 'd', -1074), (32, 'f', -149)]:
    def number():
        while True:
            x = struct.unpack('<'+fmt, rng.randbytes(width//8))[0]
            if math.isfinite(x) and x:
                return x
    for i in range(4096):
        d = abs(number())
        terms = [(number(), number()) for _ in range(rng.randrange(1, 25))]
        # Cancel all or some wide products, leave a small or subnormal residue.
        terms += [(-x, y) for x, y in terms[:len(terms) if i%2 else rng.randrange(len(terms))]]
        terms.append((2.**unit if i%3 else number(), d))
        rng.shuffle(terms)
        q = -sum(Fraction(x)*Fraction(y) for x, y in terms)/Fraction(d)
        try:
            expected = struct.unpack(fmt, struct.pack(fmt, float(q)))[0]
        except OverflowError:
            expected = -math.inf if q < 0 else math.inf
        row = [d, expected, *(v for pair in terms for v in pair)]
        rows.append(str(width)+' '+' '.join(map(bits, row)))
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp)/'verify.rs'
    path.write_text(code)
    exe = path.with_suffix('')
    subprocess.run(['rustc', '--edition=2021', '-C', 'overflow-checks=yes', '-O', path, '-o', exe], check=True)
    subprocess.run([exe], input='\n'.join(rows), text=True, check=True)
print(len(rows), 'rational dot checks passed')
