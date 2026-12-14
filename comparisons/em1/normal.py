"""Experimental normal operand specialization. No change to carry or range."""
from pathlib import Path
import shutil
shutil.copytree('../refine/src','normal/src')
p=Path('normal/src/cholesky.rs')
s=p.read_text()
a=s.index('        if !x.is_finite()',s.index('fn long_dot('))
b=s.index('    });',a)
p.write_text(s[:a]+'''        let (a,b) = (x.to_bits(), y.to_bits());
        let (i,j) = ((a>>52)&2047,(b>>52)&2047);
        let h = 1u64<<52;
        let (u,v,e) = if i.wrapping_sub(1)<2046 && j.wrapping_sub(1)<2046 {
            ((a&(h-1))|h, (b&(h-1))|h, (i+j-1) as usize)
        } else {
            if !x.is_finite() || !y.is_finite() { special -= x*y; return }
            if x == 0. || y == 0. { return }
            let ((u,i),(v,j)) = (dot_parts(x),dot_parts(y));
            (u as u64,v as u64,i+j+1)
        };
        let signed = if (a^b)>>63==0 {u as i64} else {-(u as i64)};
        bins[e / 4] += (signed as i128 * v as i128) << (e % 4);
'''+s[b:])
