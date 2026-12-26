"""Checks that the SVI fit recovers curves it should.   Run:  python -m unittest test_fit"""
import math
import unittest

import numpy as np

from vol_skew import fit_miss, fit_svi, svi_iv

# Made-up quotes on curves shaped like real short-dated SPY ones. (days, lowest strike, highest strike, SVI parameters)
# An earlier version of the search got every one of these wrong.
HARD = [
    (8, -0.0935, 0.0565, dict(a=-0.0074, b=0.0391, rho=-0.595, m=-0.0744, s=0.236)),
    (16, -0.1430, 0.0895, dict(a=-0.0153, b=0.0595, rho=-0.425, m=-0.0310, s=0.290)),
    (9, -0.1920, 0.1200, dict(a=-0.00185, b=0.0409, rho=-0.8, m=-0.135, s=0.160)),
]


def quotes(days, low, high, p):
    k = np.arange(low, high, 0.0025)
    return k, svi_iv(k, days / 365, p), days / 365, np.ones(len(k))


class Fit(unittest.TestCase):
    def test_recovers_hard_curves(self):
        for case in HARD:
            with self.subTest(days=case[0]):
                k, iv, T, w = quotes(*case)
                gap = 100 * np.abs(svi_iv(k, T, fit_svi(k, iv, T, w)) - iv).max()
                self.assertLess(gap, 0.1)  # vol points, at the worst strike

    def test_noisy_quotes(self):
        for case in HARD:
            with self.subTest(days=case[0]):
                k, iv, T, w = quotes(*case)
                noisy = iv + np.random.default_rng(1).normal(0, 0.003, len(k))
                self.assertLess(100 * abs(svi_iv(0.0, T, fit_svi(k, noisy, T, w)) - svi_iv(0.0, T, case[3])), 0.3)

    def test_curve_obeys_the_rules(self):
        for case in HARD:
            k, iv, T, w = quotes(*case)
            p = fit_svi(k, iv, T, w)
            self.assertGreaterEqual(p["a"] + p["b"] * p["s"] * math.sqrt(1 - p["rho"] ** 2), -1e-9)
            self.assertLessEqual(p["b"] * (1 + abs(p["rho"])), 4 / T + 1e-6)

    def test_a_bad_curve_is_noticed(self):
        k, iv, T, _ = quotes(*HARD[0])
        self.assertLess(fit_miss(k, iv, T, HARD[0][3]), 0.01)
        self.assertGreater(fit_miss(k, iv, T, HARD[1][3]), 1)


if __name__ == "__main__":
    unittest.main()
