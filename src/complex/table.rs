//! Reuse a checked connected table without rebuilding its large input matrices.

use std::convert::{TryFrom, TryInto};

const MAGIC: &[u8; 8] = b"BISMES01";

/// One result of [`meson_correlators`](super::meson_correlators), before averaging.
///
/// Use the digest of the *input manifest* as the ID. Include both propagation
/// directions, the ordered operator banks, configuration, mass, time pair,
/// conventions and accuracy settings. A time pair alone is not unique.
/// The caller is responsible for numerical verification before saving.
/// The checksum detects accidental damage; it does not authenticate a file.
///
/// Example: select four smaller analyses from the same 21-operator calculation.
/// The example assumes three consecutive groups of seven, constant profile last.
///
/// ```
/// use bismuth::complex::MesonTable;
/// # fn example(id: [u8; 32], checked: Vec<[f64; 2]>) -> Result<(), &'static str> {
/// let table = MesonTable::from_checked(id, 21, 21, checked)?;
/// let bytes = table.encode(); // save with std::fs::write
/// // Later: read the bytes and supply the expected ID from your records.
/// let saved = MesonTable::decode(id, &bytes)?;
/// let standard = [6, 13, 20];
/// let small = saved.select(&standard, &standard)?;
/// for start in [0, 7, 14] {
///     let group: Vec<_> = (start..start + 7).collect();
///     let block = saved.select(&group, &group)?;
///     assert_eq!(block.len(), 49);
/// }
/// # Ok(())
/// # }
/// # example([1; 32], vec![[0.; 2]; 441]).unwrap();
/// ```
pub struct MesonTable {
    id: [u8; 32],
    sinks: usize,
    sources: usize,
    values: Vec<[f64; 2]>,
}

impl MesonTable {
    /// Dimensions (sinks, sources) and checked column-major values, without a copy.
    pub fn view(&self) -> (usize, usize, &[[f64; 2]]) {
        (self.sinks, self.sources, &self.values)
    }

    /// Takes ownership of the full column-major output, without copying it.
    pub fn from_checked(
        id: [u8; 32],
        sinks: usize,
        sources: usize,
        values: Vec<[f64; 2]>,
    ) -> Result<Self, &'static str> {
        if values.is_empty() || sinks.checked_mul(sources) != Some(values.len()) {
            return Err("invalid meson table dimensions");
        }
        if !values.iter().flatten().all(|v| v.is_finite()) {
            return Err("nonfinite meson table");
        }
        Ok(Self {
            id,
            sinks,
            sources,
            values,
        })
    }

    /// Copy the requested rows and columns in the supplied order, including
    /// repetitions. Output is column-major, with sink index varying fastest.
    pub fn select(&self, rows: &[usize], cols: &[usize]) -> Result<Vec<[f64; 2]>, &'static str> {
        if rows.iter().any(|&i| i >= self.sinks) || cols.iter().any(|&j| j >= self.sources) {
            return Err("meson operator index out of bounds");
        }
        let count = rows
            .len()
            .checked_mul(cols.len())
            .ok_or("block too large")?;
        let mut block = Vec::new();
        block
            .try_reserve_exact(count)
            .map_err(|_| "block too large")?;
        for &j in cols {
            for &i in rows {
                block.push(self.values[i + self.sinks * j]);
            }
        }
        Ok(block)
    }

    /// Stable little-endian record: version, input ID, two u64 dimensions,
    /// pairs of f64 (real then imaginary), then CRC-32 of the preceding bytes.
    pub fn encode(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(60 + 16 * self.values.len());
        bytes.extend(MAGIC);
        bytes.extend(self.id);
        bytes.extend((self.sinks as u64).to_le_bytes());
        bytes.extend((self.sources as u64).to_le_bytes());
        for v in self.values.iter().flatten() {
            bytes.extend(v.to_le_bytes());
        }
        bytes.extend(crc32(&bytes).to_le_bytes());
        bytes
    }

    /// Refuse a different input ID, malformed record or damaged data.
    pub fn decode(expected: [u8; 32], bytes: &[u8]) -> Result<Self, &'static str> {
        if bytes.len() < 60 || !bytes.starts_with(MAGIC) {
            return Err("invalid meson table header");
        }
        if bytes[8..40] != expected {
            return Err("wrong meson table input ID");
        }
        let (body, checksum) = bytes.split_at(bytes.len() - 4);
        if checksum != crc32(body).to_le_bytes() {
            return Err("meson table checksum mismatch");
        }
        let dimension = |b: &[u8]| {
            usize::try_from(u64::from_le_bytes(b.try_into().unwrap()))
                .map_err(|_| "dimension too large")
        };
        let sinks = dimension(&body[40..48])?;
        let sources = dimension(&body[48..56])?;
        let data = &body[56..];
        if sinks.checked_mul(sources).and_then(|n| n.checked_mul(16)) != Some(data.len()) {
            return Err("invalid meson table length");
        }
        let values = data
            .chunks_exact(16)
            .map(|pair| {
                let (re, im) = pair.split_at(8);
                [
                    f64::from_le_bytes(re.try_into().unwrap()),
                    f64::from_le_bytes(im.try_into().unwrap()),
                ]
            })
            .collect();
        Self::from_checked(expected, sinks, sources, values)
    }
}

/// `CRC[z][b]`: the remainder of byte `b` followed by `z` zero bytes.
static CRC: [[u32; 256]; 16] = {
    let mut table = [[0; 256]; 16];
    let mut i = 0;
    while i < 16 * 256 {
        let (zeros, byte) = (i / 256, i % 256);
        let mut crc = if zeros == 0 { byte as u32 } else { table[zeros - 1][byte] };
        let mut bit = 0;
        while bit < 8 {
            crc = (crc >> 1) ^ if crc & 1 == 0 { 0 } else { 0xedb88320 };
            bit += 1;
        }
        table[zeros][byte] = crc;
        i += 1;
    }
    table
};

fn crc32(bytes: &[u8]) -> u32 {
    let (blocks, rest) = bytes.as_chunks::<16>();
    let mut crc = !0u32;
    for block in blocks {
        let block = (u128::from_le_bytes(*block) ^ u128::from(crc)).to_le_bytes();
        crc = 0;
        for (table, byte) in CRC.iter().rev().zip(block) {
            crc ^= table[usize::from(byte)];
        }
    }
    for &byte in rest {
        crc = (crc >> 8) ^ CRC[0][usize::from(crc as u8 ^ byte)];
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::complex::{meson_correlators, MesonOp::Diagonal};

    #[test]
    fn saved_blocks_match_direct_calculation() {
        let id = [79; 32];
        let f = [[1., 1.], [2., 0.], [1., -1.], [0., 1.]];
        let r = [[0., 2.], [1., 0.], [0., -1.], [3., 1.]];
        let a = [Diagonal(&[1., 2.]), Diagonal(&[-3., 1.])];
        let b = [
            Diagonal(&[0., 1.]),
            Diagonal(&[3., 2.]),
            Diagonal(&[2., -1.]),
        ];
        let mut full = vec![[0.; 2]; 6];
        let mut work = Vec::new();
        meson_correlators(2, &a, &b, &f, &r, &mut work, &mut full);
        let bytes = MesonTable::from_checked(id, 2, 3, full).unwrap().encode();
        let table = MesonTable::decode(id, &bytes).unwrap();
        let mut direct = [[0.; 2]; 6];
        meson_correlators(
            2,
            &[a[1], a[0]],
            &[b[2], b[0], b[2]],
            &f,
            &r,
            &mut work,
            &mut direct,
        );
        assert_eq!(table.select(&[1, 0], &[2, 0, 2]).unwrap(), direct);
        assert!(table.select(&[2], &[0]).is_err());
        assert!(table.select(&[0], &[3]).is_err());
        assert!(table.select(&[], &[2]).unwrap().is_empty());
    }

    #[test]
    fn wrong_inputs_corruption_and_bad_shapes_are_rejected() {
        assert_eq!(crc32(b"123456789"), 0xcbf43926);
        // Of any length, the same as bit by bit.
        let text: Vec<u8> = (0..100u32).map(|i| (i * i * 37 + i) as u8).collect();
        for part in (0..text.len()).map(|end| &text[end / 3..end]) {
            let bit = |crc: u32, _| (crc >> 1) ^ if crc & 1 == 0 { 0 } else { 0xedb88320 };
            let plain = part.iter().fold(!0, |crc, &b| (0..8).fold(crc ^ u32::from(b), bit));
            assert_eq!(crc32(part), !plain);
        }
        let id = [1; 32];
        let mut bytes = MesonTable::from_checked(id, 1, 1, vec![[-0., f64::from_bits(1)]])
            .unwrap()
            .encode();
        assert_eq!(MesonTable::decode(id, &bytes).unwrap().encode(), bytes);
        assert!(MesonTable::decode([2; 32], &bytes).is_err());
        for end in 0..bytes.len() {
            assert!(MesonTable::decode(id, &bytes[..end]).is_err());
        }
        bytes[57] ^= 1;
        assert!(MesonTable::decode(id, &bytes).is_err());
        bytes[40..48].fill(255);
        let checksum = crc32(&bytes[..bytes.len() - 4]);
        bytes[72..].copy_from_slice(&checksum.to_le_bytes());
        assert!(MesonTable::decode(id, &bytes).is_err());
        assert!(MesonTable::from_checked(id, 1, 1, vec![[f64::NAN, 0.]]).is_err());
        assert!(MesonTable::from_checked(id, usize::MAX, 2, vec![[0.; 2]]).is_err());
    }
}
