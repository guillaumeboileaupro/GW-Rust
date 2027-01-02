# SPDX-License-Identifier: GPL-3.0-only
"""Gradient and Fisher matrix against an independent pure Python calculation."""
import math
import random
import struct
import unittest

from gw_rust_native import complex_averaged_nll, complex_score_fisher

BUDGET = 1 << 20


def pack(matrix):
    return b"".join(struct.pack("<dd", complex(x).real, complex(x).imag) for row in matrix for x in row)


def product(a, b):
    return [[sum(a[i][k]*b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def combine(a, b, x=1.):
    return [[p+x*q for p, q in zip(r, s)] for r, s in zip(a, b)]


def trace(a):
    return sum(a[i][i] for i in range(3))


def inverse(a):
    """Adjugate over determinant."""
    minor = lambda i, j: (a[(i+1) % 3][(j+1) % 3]*a[(i+2) % 3][(j+2) % 3]
                          - a[(i+1) % 3][(j+2) % 3]*a[(i+2) % 3][(j+1) % 3])
    determinant = sum(a[0][j]*minor(0, j) for j in range(3))
    return [[minor(j, i)/determinant for j in range(3)] for i in range(3)]


class ScoreFisherTests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(7)
        draw = lambda: complex(rng.gauss(0, 1), rng.gauss(0, 1))

        def positive(rank, floor):
            z = [[draw() for _ in range(3)] for _ in range(rank)]
            return [[sum(v[i]*v[j].conjugate() for v in z)+floor*(i == j) for j in range(3)] for i in range(3)]

        def hermitian():
            a = [[draw() for _ in range(3)] for _ in range(3)]
            return [[a[i][j]+a[j][i].conjugate() for j in range(3)] for i in range(3)]
        self.bins, self.parameters = 70, 3
        self.observed = [positive(1+k % 3, 0.) for k in range(self.bins)]
        self.model = [positive(3, .5) for _ in range(self.bins)]
        self.derivatives = [[hermitian() for _ in range(self.bins)] for _ in range(self.parameters)]
        self.counts = [1+k % 5 for k in range(self.bins)]

    def arguments(self, unit=1.):
        scaled = lambda m: pack([[x*unit for x in row] for row in m])
        return (b"".join(map(scaled, self.observed)), b"".join(map(scaled, self.model)),
                b"".join(scaled(m) for d in self.derivatives for m in d),
                struct.pack(f"<{self.bins}Q", *self.counts))

    def unpack(self, result):
        value, gradient, fisher = result
        return value, struct.unpack(f"<{self.parameters}d", gradient), struct.unpack(f"<{self.parameters**2}d", fisher)

    def test_against_python(self):
        value, gradient, fisher = self.unpack(complex_score_fisher(*self.arguments(), 2, BUDGET))
        expected = math.fsum(complex_averaged_nll(pack(s), pack(c), n)
                             for s, c, n in zip(self.observed, self.model, self.counts))
        self.assertAlmostEqual(value/expected, 1, delta=1e-13)
        slopes, curvature = [0.]*3, [0.]*9
        for k, n in enumerate(self.counts):
            i = inverse(self.model[k])
            white = [product(i, d[k]) for d in self.derivatives]
            rest = product(i, combine(self.model[k], self.observed[k], -1.))
            for a in range(3):
                slopes[a] += n*trace(product(white[a], rest)).real
                for b in range(3):
                    curvature[3*a+b] += n*trace(product(white[a], white[b])).real
        for a in range(3):
            self.assertAlmostEqual(gradient[a], slopes[a], delta=1e-10*max(1., abs(slopes[a])))
            for b in range(3):
                size = math.sqrt(curvature[4*a]*curvature[4*b])
                self.assertAlmostEqual(fisher[3*a+b], curvature[3*a+b], delta=1e-11*size)

    def test_workers_and_units(self):
        serial = complex_score_fisher(*self.arguments(), 1, BUDGET)
        for workers in (2, 5, 64):
            self.assertEqual(serial, complex_score_fisher(*self.arguments(), workers, BUDGET))
        a = self.unpack(serial)
        b = self.unpack(complex_score_fisher(*self.arguments(1e-45), 1, BUDGET))
        self.assertAlmostEqual((b[0]-a[0])/(3*sum(self.counts)*math.log(1e-45)), 1, delta=1e-12)
        size = max(a[2])
        for x, y in zip(a[1]+a[2], b[1]+b[2]):
            self.assertAlmostEqual(x, y, delta=1e-11*size)

    def test_budget(self):
        # 64 blocks and a total of (3 + 9 + 2) sums, 3 packed matrices, output.
        required = 8*14*65+3*72+8*12
        complex_score_fisher(*self.arguments(), 1, required)
        with self.assertRaises(MemoryError):
            complex_score_fisher(*self.arguments(), 1, required-1)

    def test_refused(self):
        s, c, d, n = self.arguments()
        zero = struct.pack("<Q", 0)
        bad = ((s[:-1], c, d, n), (s, c[:-144], d, n), (s, c, d[:-144], n), (s, c, b"", n), (b"", b"", b"", b""),
               (s, c, d, n[:-8]), (s, c, d, n[:-1]), (s, c, d, zero+n[8:]), (s, pack([[0]*3]*3)+c[144:], d, n),
               (s, c, pack([[0, 1, 0], [0]*3, [0]*3])+d[144:], n),
               (s, c, pack([[float("nan"), 0, 0], [0]*3, [0]*3])+d[144:], n))
        for arguments in bad:
            with self.assertRaises(ValueError):
                complex_score_fisher(*arguments, 1, BUDGET)
        for workers in (0, 257):
            with self.assertRaises(ValueError):
                complex_score_fisher(s, c, d, n, workers, BUDGET)


if __name__ == "__main__":
    unittest.main()
