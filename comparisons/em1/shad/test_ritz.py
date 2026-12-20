"""Small independent dense checks: indefinite metric, singular pencil, reconstruction."""

import unittest

import numpy as np

from ritz import solve


class Projection(unittest.TestCase):
    def test_sides(self):
        rng = np.random.default_rng(601)

        def rand(m, n):
            return rng.normal(size=(m, n)) + 1j * rng.normal(size=(m, n))

        n = 32
        m = np.diag(np.tile([2.0, -3.0], 16))
        j = rand(n, n)
        j = (j + j.conj().T) + np.diag(np.linspace(24, 38, n))
        a = np.linalg.solve(m, j)
        w = rand(n, 10)
        w[:, 9] = w[:, 0]
        wh = w.conj().T
        z, inv, _, lost = solve(wh @ w, wh @ j @ w, wh @ m @ w, 6)
        self.assertEqual(lost, 0)
        u = w @ z
        np.testing.assert_allclose(u.conj().T @ u, np.eye(6), atol=1e-11)
        q = u @ inv @ u.conj().T @ m
        p = np.eye(n) - a @ q
        r = np.eye(n) - u @ inv @ (a @ u).conj().T @ m
        for delta in [p @ p - p, r @ r - r, p @ a - a @ r, p @ a @ u]:
            self.assertLess(np.linalg.norm(delta), 1e-10)
        self.assertGreater(np.linalg.norm(a @ p @ u), 1e-3)
        b = rand(n, 16)
        b[:, 0] = 0
        y = np.linalg.lstsq(p @ a, p @ b, rcond=1e-10)[0]
        x = q @ b + r @ y
        np.testing.assert_allclose(a @ x, b, rtol=0, atol=1e-10)
        self.assertFalse(x[:, 0].any())

    def test_truncate(self):
        i = np.eye(3)
        e = np.diag([1.0, -0.1, 1e-8])
        z, inve, cond, dropped = solve(i, e, i, 3)
        self.assertEqual(dropped, 1)
        self.assertAlmostEqual(cond, 10.0)
        np.testing.assert_allclose(z @ inve @ z.T.conj(), np.diag([1.0, -10.0, 0.0]), atol=1e-12)

    def test_reject(self):
        i = np.eye(3)
        zeros = np.zeros_like(i)
        for args in [
            (zeros, i, i),
            (i, i, zeros),
            (i, i * np.nan, i),
            (i, zeros, i),
            (i, np.triu(np.ones_like(i)), i),
        ]:
            with self.assertRaises(ValueError):
                solve(*args, 3)


if __name__ == "__main__":
    unittest.main()
