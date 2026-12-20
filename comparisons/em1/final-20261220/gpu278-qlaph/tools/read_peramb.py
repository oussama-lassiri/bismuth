#!/usr/bin/env python3
"""Read quda_laph (develop e74c74b) perambulator files; numpy only.

Files: FileNameStub.N, one per (source time, source spin), IOMap ID "Laph--QuarkPeramb",
header <PerambulatorHandlerDataFile> with <FileKey><SourceTime>,<SourceSpin> (spin 1..4),
<NumSpinComponents>, <QuarkLaphSmearingInfo><NumberLaphEigvecs>. Record key (uint32)
code = (src_ev << 17) | (snk_time << 2) | (snk_spin - 1); value = int32 Nev + Nev complex128,
element i = v_i(t_snk)^dagger . [X(snk_spin)] where X = M^-1 (gamma_4 (v_src(t_src) (x) e_src_spin)),
Dirac-Pauli basis, M = QUDA Wilson-clover operator in mass normalisation
(M = 4 + m0 - 1/2 sum_mu [(1-g_mu) U fwd + (1+g_mu) U^dag bwd] + c_sw clover), no rescaling.

block(t_src, t_snk) returns P[row, col] (4Nv x 4Nv), row = snk_spin*Nv + snk_ev,
col = src_spin*Nv + src_ev (spins 0-based), exactly as stored ("raw", Dirac-Pauli, with
the gamma_4 that quda_laph puts on the source).

Basis change to our convention (openQCD/chiral gamma basis, source without gamma_4):
    P_ours = S^dagger P_raw G4 S          (4x4 spin matrices acting on Nv x Nv blocks)
with G4 = diag(1,1,-1,-1) (Dirac-Pauli gamma_4) and S = (1/sqrt2) [[1,-1],[1,1]] (x) 1_2,
psi_DP = S psi_openQCD. Our table layout (kit compare.cpp): per sink time an 800 x 800
complex matrix stored column-major, i.e. [t][col][row], col = src_spin*200 + src_vec,
row = snk_spin*200 + snk_vec.

CLI:
  read_peramb.py STUB info
  read_peramb.py STUB block T_SRC T_SNK [--ours] [--save out.npy]
  read_peramb.py STUB compare T_SRC OURS_TABLE [--nt NT]   (relative column errors vs our table)
  read_peramb.py STUB write-table T_SRC OUT                 (our table layout, our basis)
"""
import argparse, glob, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qlaph_iomap import IOMapFile

G4 = np.diag([1.0, 1.0, -1.0, -1.0]).astype(complex)
S = np.kron(np.array([[1.0, -1.0], [1.0, 1.0]]) / np.sqrt(2.0), np.eye(2)).astype(complex)


def _tag(xml, name):
    m = re.search(rf'<{name}>\s*([^<]*?)\s*</{name}>', xml)
    if not m:
        raise ValueError(f'no <{name}> in header')
    return m.group(1)


def spin_transform(P, nv, left, right):
    """Return L P R where L, R are 4x4 spin matrices and P is (4nv x 4nv) or (..., 4nv, 4nv)."""
    sh = P.shape
    Q = P.reshape(sh[:-2] + (4, nv, 4, nv))
    Q = np.einsum('ab,...bicj,cd->...aidj', left, Q, right, optimize=True)
    return Q.reshape(sh)


def to_ours(P, nv):
    return spin_transform(P, nv, S.conj().T, G4 @ S)


def from_ours(P, nv):
    return spin_transform(P, nv, S, S.conj().T @ G4)


class Perambulators:
    def __init__(self, stub):
        files = [f for f in glob.glob(glob.escape(stub) + '.*') if re.fullmatch(r'\d+', f.rsplit('.', 1)[1])]
        if not files:
            raise SystemExit(f'no files {stub}.N')
        self.files = {}
        for f in sorted(files, key=lambda s: int(s.rsplit('.', 1)[1])):
            m = IOMapFile(f)
            if m.file_id != 'Laph--QuarkPeramb':
                continue
            h = m.header
            key = (int(_tag(h, 'SourceTime')), int(_tag(h, 'SourceSpin')))
            if key in self.files:
                raise SystemExit(f'duplicate file key {key}: {f}')
            self.files[key] = m
            self.nev = int(_tag(h, 'NumberLaphEigvecs'))
            self.nspin = int(_tag(h, 'NumSpinComponents'))
            self.header = h
        self.src_times = sorted({k[0] for k in self.files})

    def _records(self, t_src, s_src):
        """Read the whole (t_src, s_src) file once: dict code -> vector."""
        m = self.files[(t_src, s_src)]
        out = {}
        with open(m.path, 'rb') as f:
            data = f.read()
        e = m.e
        for (code,), pos in m.pos.items():
            p = 33 + pos
            size = int(np.frombuffer(data, e + 'u8', 1, p)[0])
            n = int(np.frombuffer(data, e + 'i4', 1, p + 8)[0])
            a = np.frombuffer(data, e + 'f8', 2 * n, p + 12)
            out[code] = a[0::2] + 1j * a[1::2]
        return out

    def sink_times(self, t_src):
        codes = self.files[(t_src, 1)].pos
        return sorted({(c >> 2) & 0x7FFF for (c,) in codes})

    def all_sinks(self, t_src, nt=None):
        """Raw array [t_snk][row][col] for one source time (all sink times present)."""
        nv, ns = self.nev, self.nspin
        times = self.sink_times(t_src)
        nt = nt or (max(times) + 1)
        P = np.full((nt, ns * nv, ns * nv), np.nan + 0j)
        for s_src in range(1, ns + 1):
            rec = self._records(t_src, s_src)
            for code, vec in rec.items():
                s_snk, t, ev = (code & 3), (code >> 2) & 0x7FFF, code >> 17
                P[t, s_snk * nv:(s_snk + 1) * nv, (s_src - 1) * nv + ev] = vec
        return P

    def block(self, t_src, t_snk):
        nv, ns = self.nev, self.nspin
        P = np.full((ns * nv, ns * nv), np.nan + 0j)
        for s_src in range(1, ns + 1):
            m = self.files[(t_src, s_src)]
            for ev in range(nv):
                for s_snk in range(1, ns + 1):
                    code = (ev << 17) | (t_snk << 2) | (s_snk - 1)
                    if (code,) in m.pos:
                        P[(s_snk - 1) * nv:s_snk * nv, (s_src - 1) * nv + ev] = m.complex_vector((code,))
        return P


def read_our_table(path, nt, nv=200):
    a = np.fromfile(path, dtype='<f8')
    n = 4 * nv
    if a.size != nt * n * n * 2:
        raise SystemExit(f'{path}: size {a.size * 8} != {nt * n * n * 16}')
    a = a.reshape(nt, n, n, 2)               # [t][col][row][re,im]
    return np.transpose(a[..., 0] + 1j * a[..., 1], (0, 2, 1))   # -> [t][row][col]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stub'); ap.add_argument('cmd', choices=['info', 'block', 'compare', 'write-table'])
    ap.add_argument('args', nargs='*'); ap.add_argument('--ours', action='store_true')
    ap.add_argument('--save'); ap.add_argument('--nt', type=int)
    a = ap.parse_args()
    P = Perambulators(a.stub)
    if a.cmd == 'info':
        print(f'files {len(P.files)}  Nev {P.nev}  Nspin {P.nspin}  source times {P.src_times}')
        for (t, s), m in sorted(P.files.items()):
            print(f'  t_src {t} spin {s}: {len(m.keys)} records  {m.path}')
        return
    t_src = int(a.args[0])
    if a.cmd == 'block':
        B = P.block(t_src, int(a.args[1]))
        if a.ours:
            B = to_ours(B, P.nev)
        print(f'block shape {B.shape}, missing {np.isnan(B).sum()}, |B|_F {np.linalg.norm(np.nan_to_num(B)):.10g}')
        if a.save:
            np.save(a.save, B)
        return
    raw = P.all_sinks(t_src, a.nt)
    ours = to_ours(raw, P.nev)
    if a.cmd == 'write-table':
        out = np.transpose(ours, (0, 2, 1))   # [t][col][row]
        np.stack([out.real, out.imag], -1).astype('<f8').tofile(a.args[1])
        print(f'wrote {a.args[1]} ({ours.shape[0]} sink times)')
        return
    ref = read_our_table(a.args[1], ours.shape[0], P.nev)
    have = ~np.isnan(ours).any(axis=(0, 1))          # columns present in quda_laph output
    d = ours[:, :, have] - ref[:, :, have]
    colerr = np.sqrt((abs(d) ** 2).sum(axis=(0, 1)) / (abs(ref[:, :, have]) ** 2).sum(axis=(0, 1)))
    raw_err = np.sqrt((abs(raw[:, :, have] - ref[:, :, have]) ** 2).sum() / (abs(ref[:, :, have]) ** 2).sum())
    print(f'columns compared {have.sum()} of {have.size}; sink times {ours.shape[0]}')
    print(f'max relative column error (ours basis) {colerr.max():.3e}  median {np.median(colerr):.3e}')
    print(f'(sanity: global relative difference without basis change {raw_err:.3e})')


if __name__ == '__main__':
    main()
