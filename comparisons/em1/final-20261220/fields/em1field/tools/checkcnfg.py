#!/usr/bin/env python3
"""Independent check of an openQCD export_cnfg file (pure numpy re-implementation
of the reader used by bismuth GaugeField::from_openqcd_file):
 - header, file size, max |U^dag U - 1|, max |det U - 1|,
 - average plaquette sum_p Re tr U_p/(6V) recomputed and compared with the header,
 - mean link trace and mean (1/3)Re tr U_p by orientation.
usage: checkcnfg.py FILE"""
import sys, os, struct
import numpy as np

fn = sys.argv[1]
with open(fn, 'rb') as f:
    hdr = f.read(24)
    N = struct.unpack('<4i', hdr[:16]); plaq_file, = struct.unpack('<d', hdr[16:24])
    V = N[0] * N[1] * N[2] * N[3]
    assert os.path.getsize(fn) == 24 + (V // 2) * 8 * 144, 'size mismatch'
    raw = np.frombuffer(f.read(), dtype='<f8')
links = raw.view('<c16').reshape(V // 2, 8, 3, 3)
U = np.empty(N + (4, 3, 3), dtype=np.complex128)
x0, x1, x2, x3 = np.meshgrid(*[np.arange(n) for n in N], indexing='ij')
odd = ((x0 + x1 + x2 + x3) & 1) == 1
coords = np.stack([x0[odd], x1[odd], x2[odd], x3[odd]], axis=1)  # lexicographic order, x3 fastest
for mu in range(4):
    c = coords
    U[c[:, 0], c[:, 1], c[:, 2], c[:, 3], mu] = links[:, 2 * mu]
    cm = c.copy(); cm[:, mu] = (cm[:, mu] - 1) % N[mu]
    U[cm[:, 0], cm[:, 1], cm[:, 2], cm[:, 3], mu] = links[:, 2 * mu + 1]
Uf = U.reshape(-1, 3, 3)
unit = np.abs(np.einsum('nki,nkj->nij', Uf.conj(), Uf) - np.eye(3)).max()
det = np.abs(np.linalg.det(Uf) - 1).max()
tot = 0.0; per = {}
for mu in range(4):
    for nu in range(mu + 1, 4):
        A = U[..., mu, :, :]; B = np.roll(U[..., nu, :, :], -1, axis=mu)
        C = np.roll(U[..., mu, :, :], -1, axis=nu); Dm = U[..., nu, :, :]
        P = np.einsum('...ij,...jk,...lk,...ml->...im', A, B, C.conj(), Dm.conj())
        s = np.einsum('...ii->...', P).real.sum()
        per[(mu, nu)] = s / (3 * V); tot += s
plaq = tot / (6 * V)
print('%s: lattice %s, V=%d' % (fn, 'x'.join(map(str, N)), V))
print('  header plaq %.15f  recomputed %.15f  diff %.2e  (bismuth tolerance 1e-10)' % (plaq_file, plaq, plaq - plaq_file))
print('  <P> = (1/3)Re tr U_p = %.8f   time-space %.8f  space-space %.8f' % (
    plaq / 3, np.mean([per[(0, k)] for k in (1, 2, 3)]), np.mean([per[k] for k in per if k[0] > 0])))
print('  max|U^dag U - 1| = %.2e   max|det U - 1| = %.2e   (bismuth tolerance 1e-10)' % (unit, det))
print('  mean (1/3)Re tr U_mu: %s' % ' '.join('%.5f' % (np.einsum('...ii->...', U[..., mu, :, :]).real.mean() / 3) for mu in range(4)))
