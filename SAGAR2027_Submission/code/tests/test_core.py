"""Run with: python -m unittest discover -s tests -v   (no dataset needed)."""
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.models import calibrators as C                                  # noqa: E402
from src.models.fuzzy import centres, memberships, rule_strengths        # noqa: E402
from src.preprocessing.features import build_features                    # noqa: E402

N, START, H, A = 3000, 500, 24, 0.05


def toy(seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(N, 2))
    s = rng.normal(size=N) * (1 + (z[:, 0] > 0))
    mu = rule_strengths(z[:, 0], z[:, 1], centres(z[:START, 0], 3), centres(z[:START, 1], 3))
    return s, z, mu


def every_method(s, z, mu):
    return {"split": C.split_cp(s, A, START, H), "rolling": C.rolling_cp(s, A, START, H, 300),
            "weighted": C.weighted_cp(s, A, START, H, 200, 400), "kernel": C.kernel_cp(s, A, START, H, 1.0, 400, z),
            "aci": C.aci(s, A, START, H, 0.01, 300), "pid": C.pid_tracker(s, A, START, H, 0.05),
            "fuzzy": C.fuzzy_tracker(s, A, START, H, 0.1, mu)}


class TestFuzzy(unittest.TestCase):
    def test_partition_of_unity(self):
        x = np.linspace(-5, 5, 500)
        for shape in ("triangular", "gaussian", "crisp"):
            for k in (1, 2, 3, 5):
                m = memberships(x, np.linspace(-1, 1, k), shape)
                np.testing.assert_allclose(m.sum(axis=1), 1.0, atol=1e-9)
                self.assertTrue((m >= 0).all())


class TestCausality(unittest.TestCase):
    def test_calibrators_ignore_scores_after_t_minus_h(self):
        """Changing every score from index k onwards must not change any threshold before k+h."""
        s, z, mu = toy()
        k = 2000
        s2 = s.copy()
        s2[k:] = 100.0
        a, b = every_method(s, z, mu), every_method(s2, z, mu)
        for name in a:
            np.testing.assert_allclose(a[name][START:k + H], b[name][START:k + H], err_msg=name)
            if name != "split":
                self.assertFalse(np.allclose(a[name][k + H:], b[name][k + H:]), name)

    def test_features_use_only_past(self):
        idx = pd.date_range("2015-01-01", periods=1000, freq="h")
        y = pd.Series(np.random.default_rng(0).random(1000), index=idx)
        for h in (1, 24):
            y2 = y.copy()
            y2.iloc[600:] = 9.0
            a, b = build_features(y, h), build_features(y2, h)
            pd.testing.assert_frame_equal(a.iloc[: 600 + h], b.iloc[: 600 + h])


class TestCoverage(unittest.TestCase):
    def test_single_rule_equals_scalar_quantile_tracker(self):
        s, _, _ = toy(1)
        q = C.fuzzy_tracker(s, A, START, 1, 0.05, np.ones((N, 1)))
        v = np.sort(s[:START])
        theta = v[int(np.ceil((1 - A) * (len(v) + 1))) - 1]
        for t in range(START, START + 200):
            self.assertAlmostEqual(q[t], theta)
            theta += 0.05 * v.std() * ((s[t] > q[t]) - A)

    def test_proposition_bound(self):
        """Membership-weighted miscoverage of every rule stays within the bound of Proposition 1."""
        for seed in range(5):
            s, _, mu = toy(seed)
            s = np.clip(s, -6, 6)
            B, eta = 6.0, 0.1
            q = C.fuzzy_tracker(s, A, START, H, eta, mu)
            step = eta * s[:START].std()
            T = N - START - H                      # updates actually applied
            theta1 = np.full(mu.shape[1], np.sort(s[:START])[int(np.ceil((1 - A) * (START + 1))) - 1])
            err = (s > q).astype(float)
            lhs = np.abs((mu[START:N - H] * (err[START:N - H] - A)[:, None]).sum(axis=0))
            bound = (np.sqrt(theta1 @ theta1 + T * (2 * step * B + (2 * H - 1) * step ** 2))
                     + np.linalg.norm(theta1)) / step
            self.assertTrue((lhs <= bound).all())
            np.testing.assert_allclose((mu[START:N - H] * (err[START:N - H] - A)[:, None]).sum(axis=0),
                                       (C.fuzzy_tracker.last_theta - theta1) / step, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
