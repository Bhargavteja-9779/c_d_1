"""One-sided online calibrators.

Every function estimates, for each target time t >= start, a threshold q[t] with
P(s[t] > q[t]) close to `a`, using ONLY scores with index <= t - h (delayed feedback).
The two-sided interval is obtained by calling a calibrator on +residual and -residual.
NaN scores (missing data, solar night) are never used and never scored.
"""
from bisect import insort
from collections import deque

import numpy as np


def _online(n, start, h, issue, observe):
    ptr = 0
    q = np.full(n, np.nan)
    for t in range(n):
        while ptr <= t - h:
            observe(ptr, q)
            ptr += 1
        if t >= start:
            q[t] = issue(t)
    return q


def _finite(s, upto):
    v = s[:upto]
    return v[~np.isnan(v)]


def _quantile_sorted(v, level):
    k = min(max(int(np.ceil(level * (len(v) + 1))), 1), len(v))
    return v[k - 1]


def split_cp(s, a, start, h):
    v = np.sort(_finite(s, start))
    q = np.full(len(s), np.nan)
    q[start:] = _quantile_sorted(v, 1 - a)
    return q


class _Window:
    """Sliding window kept sorted incrementally."""

    def __init__(self, size):
        self.size, self.fifo, self.sorted = size, deque(), []

    def add(self, x):
        self.fifo.append(x)
        insort(self.sorted, x)
        if len(self.fifo) > self.size:
            old = self.fifo.popleft()
            del self.sorted[np.searchsorted(self.sorted, old)]


def rolling_cp(s, a, start, h, window):
    w = _Window(window)

    def observe(i, q):
        if not np.isnan(s[i]):
            w.add(s[i])

    return _online(len(s), start, h, lambda t: _quantile_sorted(w.sorted, 1 - a), observe)


def aci(s, a, start, h, gamma, window):
    w = _Window(window)
    state = {"a": a}

    def observe(i, q):
        if np.isnan(s[i]):
            return
        if i >= start:
            state["a"] += gamma * (a - float(s[i] > q[i]))
        w.add(s[i])

    def issue(t):
        at = state["a"]
        if at <= 0:
            return w.sorted[-1]
        if at >= 1:
            return w.sorted[0]
        return _quantile_sorted(w.sorted, 1 - at)

    return _online(len(s), start, h, issue, observe)


def _weighted(s, a, start, h, window, weight_fn):
    """Weighted empirical quantile over the last `window` valid scores (value-sorted incrementally)."""
    valid = np.flatnonzero(~np.isnan(s))
    q = np.full(len(s), np.nan)
    vals, ids = np.empty(0), np.empty(0, dtype=np.int64)
    lo = hi = 0                                   # valid[lo:hi] is the current window
    for t in range(start, len(s)):
        new_hi = np.searchsorted(valid, t - h, side="right")
        while hi < new_hi:
            i = valid[hi]
            k = np.searchsorted(vals, s[i], side="right")
            vals, ids = np.insert(vals, k, s[i]), np.insert(ids, k, i)
            hi += 1
        while hi - lo > window:
            i = valid[lo]
            k = np.searchsorted(vals, s[i], side="left")
            while ids[k] != i:
                k += 1
            vals, ids = np.delete(vals, k), np.delete(ids, k)
            lo += 1
        w = weight_fn(t, ids)
        cw = np.cumsum(w)
        if cw[-1] <= 0:
            q[t] = np.quantile(vals, 1 - a)
            continue
        q[t] = vals[min(np.searchsorted(cw, (1 - a) * cw[-1]), len(vals) - 1)]
    return q


def weighted_cp(s, a, start, h, halflife, window):
    return _weighted(s, a, start, h, window, lambda t, idx: 0.5 ** ((t - idx) / halflife))


def kernel_cp(s, a, start, h, bandwidth, window, z):
    """Similarity-weighted (context-aware) calibration with a Gaussian kernel on standardised context."""
    def weight(t, idx):
        d2 = ((z[idx] - z[t]) ** 2).sum(axis=1)
        return np.exp(-d2 / (2 * bandwidth ** 2))

    return _weighted(s, a, start, h, window, weight)


def fuzzy_tracker(s, a, start, h, eta, mu, init=None):
    """FuzzCal: zero-order Takagi-Sugeno threshold q = theta . mu(z), theta learned online
    by gradient steps on the pinball loss. mu = all-ones column gives plain quantile tracking;
    one-hot mu gives crisp (Mondrian) regime tracking."""
    v = np.sort(_finite(s, start))
    step = eta * v.std()
    q0 = _quantile_sorted(v, 1 - a)
    theta = q0 * (np.ones(mu.shape[1]) if init is None else np.asarray(init, float))

    def observe(i, q):
        if i < start or np.isnan(s[i]):
            return
        theta[:] += step * (float(s[i] > q[i]) - a) * mu[i]

    q = _online(len(s), start, h, lambda t: float(mu[t] @ theta), observe)
    fuzzy_tracker.last_theta = theta.copy()
    return q


def pid_tracker(s, a, start, h, eta, c_sat=5.0):
    """Quantile tracker plus saturated integrator (Conformal PID control without scorecaster)."""
    v = np.sort(_finite(s, start))
    step = eta * v.std()
    k_i = 2 * np.abs(v - np.median(v)).max() / 10
    st = {"p": _quantile_sorted(v, 1 - a), "sum": 0.0, "n": 1}

    def observe(i, q):
        if i < start or np.isnan(s[i]):
            return
        err = float(s[i] > q[i])
        st["p"] += step * (err - a)
        st["sum"] += err - a
        st["n"] += 1

    def issue(t):
        n = st["n"]
        x = st["sum"] * np.log(n + 1) / (c_sat * (n + 1))
        x = np.clip(x, -np.pi / 2 + 1e-3, np.pi / 2 - 1e-3)
        return st["p"] + k_i * np.tan(x)

    return _online(len(s), start, h, issue, observe)
