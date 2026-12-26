//! Stable SHA-256 content names, independent of Rust's randomized map hashing.
//! Use once on creation/import, not on every use of a large field.
#[derive(Clone)]
pub struct Manifest {
    state: [u32; 8],
    block: [u8; 64],
    bytes: u64,
}

impl Default for Manifest {
    fn default() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            block: [0; 64],
            bytes: 0,
        }
    }
}
impl Manifest {
    /// Append canonical bytes. Length-prefix variable length fields.
    pub fn update(&mut self, mut data: &[u8]) {
        let start = self.bytes as usize % 64;
        self.bytes += data.len() as u64;
        if start != 0 || data.len() < 64 {
            let n = data.len().min(64 - start);
            self.block[start..start + n].copy_from_slice(&data[..n]);
            if start + n < 64 {
                return;
            }
            data = &data[n..];
            compress(&mut self.state, &[self.block]);
        }
        let (blocks, rest) = data.as_chunks();
        compress(&mut self.state, blocks);
        self.block[..rest.len()].copy_from_slice(rest);
    }

    pub fn finish(mut self) -> [u8; 32] {
        let bits = self.bytes.wrapping_mul(8);
        let mut pad = [0; 64];
        pad[0] = 0x80;
        self.update(&pad[..64 - (self.bytes as usize + 8) % 64]);
        self.update(&bits.to_be_bytes());
        let mut digest = [0; 32];
        for (out, x) in digest.chunks_mut(4).zip(self.state) {
            out.copy_from_slice(&x.to_be_bytes());
        }
        digest
    }
}

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
    0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
    0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
    0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
    0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
    0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
    0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
    0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
    0xc67178f2,
];

fn compress(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("sha") && is_x86_feature_detected!("sse4.1") {
        // SAFETY: both features were just found.
        return unsafe { compress_sha(state, blocks) };
    }
    compress_plain(state, blocks);
}

fn compress_plain(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
    for block in blocks {
        let mut w = [0u32; 64];
        for (dst, src) in w.iter_mut().zip(block.chunks_exact(4)) {
            *dst = u32::from_be_bytes(src.try_into().unwrap());
        }
        for i in 16..64 {
            let x = w[i - 15];
            let y = w[i - 2];
            let s0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
            let s1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let t = h
                .wrapping_add(s1)
                .wrapping_add((e & f) ^ (!e & g))
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let u = s0.wrapping_add((a & b) ^ (a & c) ^ (b & c));
            [a, b, c, d, e, f, g, h] = [t.wrapping_add(u), a, b, c, d.wrapping_add(t), e, f, g];
        }
        for (v, x) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *v = v.wrapping_add(x);
        }
    }
}

/// The same with the instructions for it, which do two rounds each.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,sse4.1")]
fn compress_sha(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
    use std::arch::x86_64::*;
    // SAFETY: a plain copy of 16 bytes in either direction.
    let load = |v: [u32; 4]| unsafe { std::mem::transmute::<[u32; 4], __m128i>(v) };
    let store = |v: __m128i| unsafe { std::mem::transmute::<__m128i, [u32; 4]>(v) };
    let [a, b, c, d, e, f, g, h] = *state;
    // The instructions want the state in this order, last entry highest.
    let (mut abef, mut cdgh) = (load([f, e, b, a]), load([h, g, d, c]));
    for block in blocks {
        let before = (abef, cdgh);
        let mut w = [load([0; 4]); 4];
        for (w, bytes) in w.iter_mut().zip(block.as_chunks::<16>().0) {
            let word = |i: usize| u32::from_be_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
            *w = load([word(0), word(4), word(8), word(12)]);
        }
        for (i, k) in K.as_chunks::<4>().0.iter().enumerate() {
            if i >= 4 {
                let [w0, w1, w2, w3] = [0, 1, 2, 3].map(|j| w[(i + j) % 4]);
                let sum = _mm_add_epi32(_mm_sha256msg1_epu32(w0, w1), _mm_alignr_epi8::<4>(w3, w2));
                w[i % 4] = _mm_sha256msg2_epu32(sum, w3);
            }
            let wk = _mm_add_epi32(w[i % 4], load(*k));
            cdgh = _mm_sha256rnds2_epu32(cdgh, abef, wk);
            abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32::<0x0E>(wk));
        }
        (abef, cdgh) = (_mm_add_epi32(abef, before.0), _mm_add_epi32(cdgh, before.1));
    }
    let ([f, e, b, a], [h, g, d, c]) = (store(abef), store(cdgh));
    *state = [a, b, c, d, e, f, g, h];
}

pub fn digest(bytes: &[u8]) -> [u8; 32] {
    let mut m = Manifest::default();
    m.update(bytes);
    m.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// All ways to cut a text give one digest, with and without the instructions.
    #[test]
    fn digests_do_not_depend_on_the_pieces_or_the_processor() {
        let hex = |d: [u8; 32]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
        assert_eq!(hex(digest(b"abc")), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(hex(digest(b"")), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(hex(digest(&[b'a'; 1_000_000])), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
        let text: Vec<u8> = (0..400u32).map(|i| (i * i * 37 + i) as u8).collect();
        for end in 0..text.len() {
            for step in [1, 7, 63, 64, 65, 200] {
                let mut m = Manifest::default();
                text[..end].chunks(step).for_each(|part| m.update(part));
                assert_eq!(m.finish(), digest(&text[..end]));
            }
        }
        let (mut plain, mut best) = (Manifest::default().state, Manifest::default().state);
        compress_plain(&mut plain, text.as_chunks().0);
        compress(&mut best, text.as_chunks().0);
        assert_eq!(plain, best);
    }
}
