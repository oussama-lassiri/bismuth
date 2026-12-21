#!/usr/bin/env python3
"""Read an openQCD ms3 (*.ms3.dat) or qcd1 (*.ms.dat) Wilson-flow data file and
print t0/a^2 per record, defined by t^2 <E(t)> = 0.3 with the clover
(symmetric field tensor) E = (1/4) G^a G^a = Ysl summed / V.
Also prints w0 (t d/dt t^2E = 0.3) and the topological charge Q at the
largest flow time.  usage: flow.py FILE V [--table]"""
import struct, sys, math

def read(fn):
    with open(fn, 'rb') as f:
        b = f.read()
    dn, nn, tmax = struct.unpack_from('<3i', b, 0)
    eps, = struct.unpack_from('<d', b, 12)
    off = 20
    rec = []
    n = 3 * (nn + 1) * tmax
    while off + 4 + 8 * n <= len(b):
        nc, = struct.unpack_from('<i', b, off); off += 4
        v = struct.unpack_from('<%dd' % n, b, off); off += 8 * n
        W = [v[(0 * (nn + 1) + i) * tmax:(0 * (nn + 1) + i + 1) * tmax] for i in range(nn + 1)]
        Y = [v[(1 * (nn + 1) + i) * tmax:(1 * (nn + 1) + i + 1) * tmax] for i in range(nn + 1)]
        Q = [v[(2 * (nn + 1) + i) * tmax:(2 * (nn + 1) + i + 1) * tmax] for i in range(nn + 1)]
        rec.append((nc, W, Y, Q))
    return dn, nn, tmax, eps, rec

def crossing(ts, ys, target):
    for i in range(1, len(ts)):
        if (ys[i - 1] - target) * (ys[i] - target) <= 0 and ys[i] != ys[i - 1]:
            # quadratic interpolation through i-1,i,i+1 (or i-2,i-1,i) refined by bisection
            j = min(max(i - 1, 1), len(ts) - 2)
            x0, x1, x2 = ts[j - 1], ts[j], ts[j + 1]
            y0, y1, y2 = ys[j - 1], ys[j], ys[j + 1]
            def p(x):
                return (y0 * (x - x1) * (x - x2) / ((x0 - x1) * (x0 - x2)) +
                        y1 * (x - x0) * (x - x2) / ((x1 - x0) * (x1 - x2)) +
                        y2 * (x - x0) * (x - x1) / ((x2 - x0) * (x2 - x1)))
            a, b = ts[i - 1], ts[i]
            for _ in range(60):
                m = 0.5 * (a + b)
                if (p(a) - target) * (p(m) - target) <= 0: b = m
                else: a = m
            return 0.5 * (a + b)
    return float('nan')

def analyse(fn, V):
    dn, nn, tmax, eps, rec = read(fn)
    ts = [i * dn * eps for i in range(nn + 1)]
    out = []
    for nc, W, Y, Q in rec:
        E = [sum(Y[i]) / V for i in range(nn + 1)]
        t2E = [ts[i] ** 2 * E[i] for i in range(nn + 1)]
        t0 = crossing(ts, t2E, 0.3)
        # W(t) = t d/dt (t^2 E), central differences
        tm, Wt = [], []
        for i in range(1, nn):
            tm.append(ts[i]); Wt.append(ts[i] * (t2E[i + 1] - t2E[i - 1]) / (ts[i + 1] - ts[i - 1]))
        w0sq = crossing(tm, Wt, 0.3)
        out.append((nc, t0, math.sqrt(w0sq) if w0sq == w0sq else float('nan'), sum(Q[-1]), ts, t2E))
    return out

if __name__ == '__main__':
    fn, V = sys.argv[1], int(sys.argv[2])
    res = analyse(fn, V)
    print('# record  t0/a^2  w0/a  Q(t_max)')
    for nc, t0, w0, q, ts, t2E in res:
        print('%6d %.5f %.5f %+.3f' % (nc, t0, w0, q))
    if '--table' in sys.argv:
        for nc, t0, w0, q, ts, t2E in res:
            print('# record', nc)
            for t, y in zip(ts, t2E):
                print('%.3f %.6f' % (t, y))
