#!/usr/bin/env python3
"""Mean plaquette with binned error from an hb.c log. usage: plaqstat.py LOG [skip]"""
import sys, math
fn = sys.argv[1]; skip = int(sys.argv[2]) if len(sys.argv) > 2 else 500
x = [float(l.split()[1]) for l in open(fn) if l.strip() and not l.startswith('#') and int(l.split()[0]) > skip]
n = len(x); m = sum(x) / n
print('%s: iterations %d..%d (n=%d) mean plaq %.7f' % (fn, skip + 1, skip + n, n, m))
for b in (1, 5, 10, 25, 50):
    nb = n // b
    if nb < 4: break
    bm = [sum(x[i * b:(i + 1) * b]) / b for i in range(nb)]
    mm = sum(bm) / nb
    err = math.sqrt(sum((y - mm) ** 2 for y in bm) / (nb * (nb - 1)))
    print('  bin %3d: err %.7f' % (b, err))
# first/second half
h = n // 2
print('  first half %.7f  second half %.7f' % (sum(x[:h]) / h, sum(x[h:]) / (n - h)))
