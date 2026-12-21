#!/usr/bin/env python3
"""Convert a distillation basis to quda_laph LapH-eigenvector files.

Input (ours): little-endian float64, order [t][vector][xyz][colour][re,im] with
xyz = (x*n + y)*n + z, i.e. z fastest; x,y,z = openQCD directions 1,2,3, t = openQCD 0.
Spatial extent n, time extent T, nv vectors per time slice in the file.

Output (quda_laph develop e74c74b, read by LAPH_QUARK_PERAMBULATORS via
<SmearedQuarkFileStub>STUB</SmearedQuarkFileStub>): one IOMap file per vector index k,
named STUB_level.k, file ID "Laph--SmearedQuarkLevelFile", header
<LaphEigenvectors> with GluonStoutSmearingInfo / QuarkLaphSmearingInfo that must match the
task XML exactly (stout iterations, rho, sigma cutoff, NumberLaphEigvecs = number of files),
one record (key LevelKey=k) holding a 4-D ColorVector LattField: double precision,
lexicographic x fastest ... t slowest, colour fastest. quda_laph's CERN reader maps
openQCD (x0,x1,x2,x3) -> (t,x,y,z), so only the spatial index order is transposed here.

No phase convention is imposed (quda_laph only applies its 'site (0,0,0) colour 0 real
positive' convention to vectors it computes itself). Vectors are copied bit-for-bit.

Usage: basis_to_qlaph.py BASIS n T nv_in STUB [--nev N] [--stout-iter 0] [--stout-rho 0.0]
       [--sigma 1.0] [--template EXISTING_qlaph_level_file]
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qlaph_iomap import write_iomap, IOMapFile
import struct, re


def header_xml(args, k):
    if args.template:
        h = IOMapFile(args.template).header
        h = re.sub(r'<NumberLaphEigvecs>\s*\d+\s*</NumberLaphEigvecs>',
                   f'<NumberLaphEigvecs>{args.nev}</NumberLaphEigvecs>', h)
        h, n = re.subn(r'<Level>\s*\d+\s*</Level>', f'<Level>{k}</Level>', h)
        if n != 1:
            raise SystemExit('template header has no unique <Level>')
        return h
    return ('<LaphEigenvectors>'
            f'<GluonStoutSmearingInfo><LinkIterations>{args.stout_iter}</LinkIterations>'
            f'<LinkStapleWeight>{args.stout_rho!r}</LinkStapleWeight></GluonStoutSmearingInfo>'
            '<GaugeConfigurationInfo><Note>converted by basis_to_qlaph.py; not checked by '
            'quda_laph</Note></GaugeConfigurationInfo>'
            f'<QuarkLaphSmearingInfo><LaphSigmaCutoff>{args.sigma!r}</LaphSigmaCutoff>'
            f'<NumberLaphEigvecs>{args.nev}</NumberLaphEigvecs></QuarkLaphSmearingInfo>'
            f'<Level>{k}</Level></LaphEigenvectors>')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('basis'); ap.add_argument('n', type=int); ap.add_argument('T', type=int)
    ap.add_argument('nv_in', type=int); ap.add_argument('stub')
    ap.add_argument('--nev', type=int, help='number of vectors to write (default nv_in)')
    ap.add_argument('--stout-iter', type=int, default=0)
    ap.add_argument('--stout-rho', type=float, default=0.0)
    ap.add_argument('--sigma', type=float, default=1.0)
    ap.add_argument('--template')
    a = ap.parse_args()
    a.nev = a.nev or a.nv_in
    n, T = a.n, a.T
    v3 = n ** 3
    expect = T * a.nv_in * v3 * 3 * 16
    if os.path.getsize(a.basis) != expect:
        raise SystemExit(f'basis size {os.path.getsize(a.basis)} != {expect}')
    if not 0 < a.nev <= a.nv_in:
        raise SystemExit('bad --nev')
    B = np.memmap(a.basis, dtype='<f8', mode='r', shape=(T, a.nv_in, n, n, n, 3, 2))
    fid = 'Laph--SmearedQuarkLevelFile'
    head = struct.pack('<6I', 4, n, n, n, T, 48)
    for k in range(a.nev):
        # [t][x][y][z][c][2] -> [t][z][y][x][c][2]
        field = np.ascontiguousarray(np.transpose(B[:, k], (0, 3, 2, 1, 4, 5)), dtype='<f8')
        write_iomap(f'{a.stub}_level.{k}', fid, header_xml(a, k), [(k, head + field.tobytes())])
    print(f'wrote {a.nev} files {a.stub}_level.0..{a.nev - 1}  ({n}^3 x {T}, double)')


if __name__ == '__main__':
    main()
