"""Checks for the v2 calibrators (no dataset needed)."""
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from src.models import adaptive as A2                       # noqa: E402
from src.models import calibrators as C                     # noqa: E402
from src.preprocessing.features import active_mask           # noqa: E402
from test_core import A, H, N, START, toy                   # noqa: E402


def methods(s, z, mu):
    lin = np.column_stack([np.ones(len(s)), np.clip(z, -3, 3)])
    return {"agg_local": A2.agg_tracker(s, A, START, H, mu, lin, 1.0, 0.01),
            "agg_global": A2.agg_tracker(s, A, START, H, mu, lin, 1.0, 0.01, local=False),
            "imbalance": A2.imbalance_tracker(s, A, START, H, mu, lin, 0.05, 1.0, 0.02),
            "betting": A2.betting_tracker(s, A, START, H, mu)}


class TestAdaptive(unittest.TestCase):
    def test_causality(self):
        s, z, mu = toy()
        k = 2000
        s2 = s.copy()
        s2[k:] = 100.0
        a, b = methods(s, z, mu), methods(s2, z, mu)
        for name in a:
            np.testing.assert_allclose(a[name][START:k + H], b[name][START:k + H], err_msg=name)
            self.assertFalse(np.allclose(a[name][k + H:], b[name][k + H:]), name)

    def test_single_expert_equals_fixed_step(self):
        s, _, mu = toy(2)
        one = np.ones((N, 1))
        q1 = A2.agg_tracker(s, A, START, H, mu, one, 1.0, 0.01, etas=(0.05,))
        q2 = C.fuzzy_tracker(s, A, START, H, 0.05, mu)
        np.testing.assert_allclose(q1[START:], q2[START:])

    def test_no_imbalance_gain_equals_fixed_step(self):
        s, _, mu = toy(3)
        q1 = A2.imbalance_tracker(s, A, START, H, mu, np.ones((N, 1)), 0.05, 0.0, 0.02)
        np.testing.assert_allclose(q1[START:], C.fuzzy_tracker(s, A, START, H, 0.05, mu)[START:])

    def test_interleaved_betting_stays_bounded_under_delay(self):
        s, _, mu = toy(4)
        q = A2.betting_tracker(s, A, START, 24, mu)
        self.assertLess(np.abs(q[START:]).max(), 10 * np.nanmax(np.abs(s)))

    def test_correction_layer(self):
        """Causal; identity for eta = 0; rule-wise bound holds for the final offset even with a bad base."""
        for seed in range(3):
            s, _, mu = toy(seed)
            s = np.clip(s, -6, 6)
            rng = np.random.default_rng(seed)
            base = rng.normal(0, 3, N)                       # arbitrary (useless) base offsets
            eta, bound, B = 0.05, 4.0, 6.0
            q = A2.corrected_tracker(s, A, START, H, mu, base, eta, bound)
            np.testing.assert_allclose(A2.corrected_tracker(s, A, START, H, mu, base, 0.0, bound)[START:],
                                       np.clip(base, -bound, bound)[START:])
            s2 = s.copy()
            s2[2000:] = 6.0
            q2 = A2.corrected_tracker(s2, A, START, H, mu, base, eta, bound)
            np.testing.assert_allclose(q[START:2000 + H], q2[START:2000 + H])
            step = eta * s[:START].std()
            T = N - START - H
            bnd = np.sqrt(T * (2 * step * (B + bound) + (2 * H - 1) * step ** 2)) / step
            err = (s > q).astype(float)
            lhs = np.abs((mu[START:N - H] * (err[START:N - H] - A)[:, None]).sum(axis=0))
            self.assertTrue((lhs <= bnd).all())
            # the bound above is loose, so also require what can actually fail: after a transient, the layer
            # repairs a persistently biased base in every rule
            biased = np.full(N, -2.0)
            fixed = A2.corrected_tracker(s, A, START, H, mu, biased, 0.2, bound)
            half = slice(N // 2, N - H)

            def worst(q, pick):
                miss = (mu[half] * ((s > q)[half] - A)[:, None]).sum(axis=0) / mu[half].sum(axis=0)
                return pick(np.abs(miss))

            self.assertLess(worst(fixed, np.max), 0.04)
            self.assertGreater(worst(biased, np.min), 0.5)

    def test_months_missing_from_training_are_still_scored(self):
        idx = pd.date_range("2012-04-01", "2014-03-31 23:00", freq="h")
        y = pd.Series(np.where((idx.hour >= 7) & (idx.hour <= 17), 0.5, 0.0), index=idx)
        on = active_mask(y, "solar", {"train_start": "2012-04-01", "train_end": "2013-01-01"})
        for month in (2, 3):
            self.assertEqual(int(on[(idx.year == 2014) & (idx.month == month)].sum()),
                             11 * (28 if month == 2 else 31))

    def test_first_order_bound(self):
        """Proposition 1 with rule inputs x: membership-weighted miscoverage stays within the bound."""
        for seed in range(3):
            s, z, mu = toy(seed)
            s = np.clip(s, -6, 6)
            lin = np.column_stack([np.ones(N), np.clip(z, -3, 3)])
            psi = (mu[:, :, None] * lin[:, None, :]).reshape(N, -1)
            init = np.tile([1.0, 0, 0], mu.shape[1])
            eta, B = 0.05, 6.0
            q = C.fuzzy_tracker(s, A, START, H, eta, psi, init)
            step = eta * s[:START].std()
            T, X2 = N - START - H, (np.linalg.norm(psi, axis=1) ** 2).max()
            q0 = np.sort(s[:START])[int(np.ceil((1 - A) * (START + 1))) - 1]
            th1 = np.linalg.norm(q0 * init)
            bound = (th1 + np.sqrt(th1 ** 2 + T * (2 * step * B + (2 * H - 1) * step ** 2 * X2))) / step
            err = (s > q).astype(float)
            lhs = np.abs((mu[START:N - H] * (err[START:N - H] - A)[:, None]).sum(axis=0))
            self.assertTrue((lhs <= bound).all())


if __name__ == "__main__":
    unittest.main()
