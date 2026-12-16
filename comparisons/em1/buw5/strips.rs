//! Pack eight rows at a time so that both terms of each compensated
//! projection stay in contiguous registers across the entire inner product.
use super::{B, C, MesonOp, Z};
type Row = [f64;8];
pub struct Packed<'a> {
    op: MesonOp<'a>,
    rows: Vec<[Row;2]>,
}
impl<'a> Packed<'a> {
    pub fn new(n: usize, op: MesonOp<'a>) -> Self {
        let h = n/2;
        let mut rows = vec![];
        match op {
            MesonOp::Diagonal(d) => assert_eq!(d.len(),n),
            MesonOp::Paired(a) | MesonOp::Cross(a) => {
                assert_eq!(a.len(), h*h);
                rows.resize(h.div_ceil(8)*h, [[0.;8];2]);
                for (i,u) in rows.chunks_mut(h).enumerate() {
                    for (dst,col) in u.iter_mut().zip(a.chunks_exact(h)) {
                        for (j,&[p,q]) in col[i*8..].iter().take(8).enumerate() {
                            dst[0][j] = p;
                            dst[1][j] = q;
                        }
                    }
                }
            }
        }
        Self { op, rows }
    }
}

#[inline(always)]
fn step(hi: &mut Row, lo: &mut Row, a: Row, b: f64) {
    for k in 0..8 {
        let p = a[k]*b;
        let s = hi[k]+p;
        let v = s-hi[k];
        lo[k] += ((hi[k] - (s-v)) + (p-v)) + a[k].mul_add(b,-p);
        hi[k] = s;
    }
}

pub fn project(n: usize, bank: &Packed, m: &[Z], r: usize, c: usize, transpose: bool, tile: &mut [C]) {
    let h = n/2;
    let rows = B.min(h-r%h);
    tile.fill(C::default());
    for col in 0..B.min(h-c%h) {
        let x = &m[(c+col)*n..][..n];
        let mut y = [C::default(); B];
        match bank.op {
            MesonOp::Diagonal(d) => for i in 0..rows {
                for k in 0..2 { y[i][k].product(d[r+i], x[r+i][k]); }
            },
            MesonOp::Paired(_) | MesonOp::Cross(_) => {
                let cross = matches!(bank.op, MesonOp::Cross(_));
                let start = if (r >= h) ^ cross { h } else { 0 };
                let sign = if r >= h && cross { -1. } else { 1. };
                for base in (0..rows).step_by(8) {
                    let u = &bank.rows[(r%h+base)/8*h..][..h];
                    let [mut a,mut b,mut d,mut e] = [[0.;8];4];
                    for (&[p,q], &[re,im]) in u.iter().zip(&x[start..start+h]) {
                        step(&mut a,&mut b,p,sign*re);
                        step(&mut d,&mut e,q,sign*re);
                        step(&mut a,&mut b,q,-sign*im);
                        step(&mut d,&mut e,p,sign*im);
                    }
                    for i in 0..8.min(rows-base) {
                        y[base+i][0] = super::Sum { hi: a[i], lo: b[i] };
                        y[base+i][1] = super::Sum { hi: d[i], lo: e[i] };
                    }
                }
            }
        }
        for i in 0..rows { tile[if transpose { i*B+col } else { col*B+i }] = y[i]; }
    }
}
