"""Minimal reader/writer for quda_laph IOMap files (numpy only).

Layout (quda_laph develop e74c74b, source/io_map.h + io_fm_handler.{h,cc}):
  byte 0         endian char 'L' or 'B'
  bytes 1..32    file-type ID, space padded to 32 chars
  -- "data start" = byte 33; every position below is relative to it --
  +0   uint64    map start position (0 while a write is in progress = corrupt)
  +8   char      'Y'/'N'  checksums stored
  +9   int32 n + n chars   header string (XML)
  records:       uint64 size, payload[size], (uint32 checksum if 'Y')
  map:           uint64 nrecords, uint64 keysize, keys[nrecords] (keysize bytes each,
                 written as uint32 words), uint64 pos[nrecords], (uint32 checksum), 'E'
Payloads used here:
  LattField:     uint32[6] = (4, NX, NY, NZ, NT, bytes_per_site), then the field in
                 lexicographic order x fastest, t slowest; per site colour (and spin)
                 components, complex re/im, colour fastest.
  vector<complex<double>>: int32 n, then n*(re,im) float64.
"""
import struct
import numpy as np

DATA_START = 33


class IOMapFile:
    def __init__(self, path):
        self.path = path
        with open(path, 'rb') as f:
            head = f.read(DATA_START)
            self.endian = chr(head[0])
            if self.endian not in 'LB':
                raise ValueError(f'{path}: bad endian char {head[0]!r}')
            self.e = '<' if self.endian == 'L' else '>'
            self.file_id = head[1:].decode().rstrip(' ')
            mapstart, cks = struct.unpack(self.e + 'Qc', f.read(9))
            if mapstart == 0:
                raise ValueError(f'{path}: map start 0 (file from an aborted run)')
            self.checksums = cks == b'Y'
            (n,) = struct.unpack(self.e + 'i', f.read(4))
            self.header = f.read(n).decode()
            f.seek(DATA_START + mapstart)
            nrec, keysize = struct.unpack(self.e + 'QQ', f.read(16))
            if keysize % 4:
                raise ValueError('key size not a multiple of 4')
            keys = np.frombuffer(f.read(nrec * keysize), dtype=self.e + 'u4').reshape(nrec, keysize // 4)
            pos = np.frombuffer(f.read(nrec * 8), dtype=self.e + 'u8')
            if self.checksums:
                f.read(4)
            if f.read(1) != b'E':
                raise ValueError(f'{path}: missing end marker')
        self.keys = [tuple(int(v) for v in k) for k in keys]
        self.pos = {k: int(p) for k, p in zip(self.keys, pos)}

    def raw(self, key):
        """Return the payload bytes of record `key` (tuple of uint32 words)."""
        with open(self.path, 'rb') as f:
            f.seek(DATA_START + self.pos[key])
            (size,) = struct.unpack(self.e + 'Q', f.read(8))
            return f.read(size)

    def complex_vector(self, key):
        b = self.raw(key)
        (n,) = struct.unpack(self.e + 'i', b[:4])
        a = np.frombuffer(b, dtype=self.e + 'f8', count=2 * n, offset=4)
        return (a[0::2] + 1j * a[1::2]).astype(np.complex128)

    def latt_field(self, key, elems=3):
        """Return (extents (NX,NY,NZ,NT), complex array [T][Z][Y][X][elems]).

        elems = complex numbers per site: 3 ColorVector, 12 ColorSpinVector, 9 ColorMatrix."""
        b = self.raw(key)
        sz = struct.unpack(self.e + '6I', b[:24])
        if sz[0] != 4:
            raise ValueError('LattField with Ndim != 4')
        nx, ny, nz, nt, bps = sz[1:]
        word = bps // (2 * elems)
        if word not in (4, 8) or word * 2 * elems != bps:
            raise ValueError(f'bytes per site {bps} does not fit {elems} complex elements')
        if len(b) - 24 != nx * ny * nz * nt * bps:
            raise ValueError('LattField size mismatch')
        a = np.frombuffer(b, dtype=self.e + ('f8' if word == 8 else 'f4'), offset=24)
        a = (a[0::2] + 1j * a[1::2]).astype(np.complex128).reshape(nt, nz, ny, nx, elems)
        return (nx, ny, nz, nt), a


def write_iomap(path, file_id, header, records, keywords=1):
    """Write a new little-endian IOMap file without checksums.

    records: list of (key, payload_bytes); key = int or tuple of uint32 words.
    Records are written in the given order; the map is sorted by key like std::map.
    """
    if len(file_id) > 32:
        raise ValueError('file id too long')
    with open(path, 'xb') as f:
        f.write(b'L' + file_id.ljust(32).encode())
        f.write(struct.pack('<Q', 0))  # map start placeholder
        f.write(b'N')
        hb = header.encode()
        f.write(struct.pack('<i', len(hb)) + hb)
        pos = {}
        for key, payload in records:
            key = key if isinstance(key, tuple) else (key,)
            if len(key) != keywords:
                raise ValueError('key width')
            pos[key] = f.tell() - DATA_START
            f.write(struct.pack('<Q', len(payload)))
            f.write(payload)
        mapstart = f.tell() - DATA_START
        keys = sorted(pos)
        f.write(struct.pack('<QQ', len(keys), 4 * keywords))
        f.write(np.asarray(keys, dtype='<u4').tobytes())
        f.write(np.asarray([pos[k] for k in keys], dtype='<u8').tobytes())
        f.write(b'E')
        f.seek(DATA_START)
        f.write(struct.pack('<Q', mapstart))
