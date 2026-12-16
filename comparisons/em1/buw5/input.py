"""Generate synthetic paired, nearly paired or unrelated propagators for --meson."""
import sys
import numpy as np


def write(path, n, seed, case):
    rng = np.random.default_rng(seed)
    signs = np.repeat([1., -1.], n // 2)

    def matrix(k):
        return rng.uniform(-1, 1, (k, k, 2)).view(np.complex128).reshape(k, k)

    # Work in the serialized order, i.e. these arrays represent transposes.
    f = matrix(n)
    r = matrix(n)
    if case != 'random':
        noise = r
        r = (f.T.conj() * signs) * signs[:, None]
        if case == 'near':
            r += noise * 2.**-39
    if case == 'profile':
        # Surrogate spectra in units of the highest mode. G times each
        # operator is Hermitian, making the entire table real in exact math.
        lam = np.sort(rng.uniform(0., 1., (2, n//4)), axis=1)
        widths = np.geomspace(.15, 2., 7)
        g = np.exp(-.5 * (lam[:, None, :] / widths[None, :, None])**2)
    with open(path, 'xb') as file:
        for a in (f, r):
            a.astype('<c16').tofile(file)
        if case == 'profile':
            for bank in g:
                for _ in range(2):
                    a = matrix(n//2)
                    a = (a + a.conj().T) / np.sqrt(n)
                    for w in bank:
                        v = np.tile(w, 2)
                        (a * np.outer(v, v)).astype('<c16').tofile(file)
            (np.tile(g**2, (1, 1, 4))*signs).astype('<f8').tofile(file)
            return
        for _ in range(28):
            matrix(n//2).astype('<c16').tofile(file)
        weights = rng.uniform(.25, 1., (14, n))
        if case == 'exact':
            weights = np.exp2(np.floor(4 * weights) - 3)
        (signs * weights).astype('<f8').tofile(file)


if __name__ == '__main__':
    dst, size, seed, case = sys.argv[1:]
    assert case in ('exact', 'near', 'random', 'profile')
    write(dst, int(size), int(seed), case)
