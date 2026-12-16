//! Share exact quarter turns across the four quadrants of a trace tile.
use super::{B, C, MesonOp, Packed, Sum, Z, project};
pub type Tile = [C; B*B];

pub enum Entry<'a> {
    Direct(Packed<'a>),
    Turn(usize, bool),
}

pub fn pack<'a>(n: usize, ops: &[MesonOp<'a>]) -> Vec<Entry<'a>> {
    ops.iter().map(|&op| {
        if let MesonOp::Cross(a) = op {
            assert_eq!(a.len(), (n/2)*(n/2));
            for (p,&other) in ops.iter().enumerate() {
                if let MesonOp::Paired(b) = other {
                    for plus in [true,false] {
                        if a.len()==b.len() && a.iter().zip(b).all(|(&x,&[re,im])|
                            x == if plus { [-im,re] } else { [im,-re] }) {
                            return Entry::Turn(p,plus);
                        }
                    }
                }
            }
        }
        Entry::Direct(Packed::new(n,op))
    }).collect()
}

pub fn fill(n: usize, ops: &[Entry], m: &[Z], r: usize, c: usize, tr: bool, tiles: &mut [Tile]) {
    let h = n/2;
    let neg = |v: Sum| Sum { hi: -v.hi, lo: -v.lo };
    for (q,group) in tiles.chunks_mut(ops.len()).enumerate() {
        let (i,j) = (r+(q%2)*h,c+(q/2)*h);
        let (i,j) = if tr { (j,i) } else { (i,j) };
        for (op,tile) in ops.iter().zip(group) {
            if let Entry::Direct(p) = op { project(n,p,m,i,j,tr,tile); }
        }
    }
    let bit = if tr { 2 } else { 1 };
    for (idx,op) in ops.iter().enumerate() {
        if let &Entry::Turn(partner,plus) = op {
            for q in 0..4 {
                let src = (q^bit)*ops.len()+partner;
                let dst = q*ops.len()+idx;
                let positive = plus ^ (q&bit!=0);
                for i in 0..B*B {
                    let [x,y] = tiles[src][i];
                    tiles[dst][i] = if positive { [neg(y),x] } else { [y,neg(x)] };
                }
            }
        }
    }
}
