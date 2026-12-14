from pathlib import Path
p=Path('src/cholesky.rs')
s=p.read_text()
a=s.index('/// with a 53-bit integer m even')
b=s.index('pub(crate) fn inverse_dot',a)
s=s[:a]+'''/// with a 53-bit integer m even for subnormals (no hidden bit then). A signed
/// product shifted by at most 3 fits in 109 magnitude bits. After 2^17 terms
/// a bin is below 2^126 + 16, leaving room for carries from the preceding bin.
/// 1072 hexadecimal digits cover 4196 product bits, a guard bit and the carry
/// from any addressable input. Repack in the division radix after the last carry.
'''+s[b:]
s=s.replace('[0i128; 134]','[0i128; 1072]').replace('[i128; 134]','[i128; 1072]').replace('0..133 { b[k+1] += b[k] >> 32; b[k] = b[k] as u32 as i128;', '0..1071 { b[k+1] += b[k] >> 4; b[k] &= 15;').replace('1 << 30','1 << 17')
a=s.index('        let (p, k, shift) = (signed')
b=s.index('    });',a)
s=s[:a]+'''        let e = i + j + 1;
        bins[e / 4] += (signed as i128 * v as i128) << (e % 4);
'''+s[b:]
s=s.replace('bins[2*k] | (bins[2*k+1] << 32)','bins[16*k..16*k+16].iter().rev().fold(0, |v, &x| (v << 4) | x)')
p.write_text(s)
