"""Triangular fuzzy partitions (Ruspini: memberships sum to one) and product-rule firing strengths."""
import numpy as np


def centres(values, n_sets):
    """Set centres at evenly spread quantiles of the initialisation data (10%..90%)."""
    if n_sets == 1:
        return np.array([0.0])
    c = np.quantile(values[~np.isnan(values)], np.linspace(0.1, 0.9, n_sets))
    for i in range(1, n_sets):
        c[i] = max(c[i], c[i - 1] + 1e-6)
    return c


def memberships(x, c, shape="triangular"):
    """(n, len(c)) membership matrix. Outer sets are shoulders."""
    x = np.nan_to_num(x, nan=c[len(c) // 2])
    n, k = len(x), len(c)
    if k == 1:
        return np.ones((n, 1))
    if shape == "gaussian":
        width = np.diff(c).mean() / 1.5 + 1e-9
        xc = np.clip(x, c[0], c[-1])
        m = np.exp(-0.5 * ((xc[:, None] - c[None, :]) / width) ** 2)
        return m / m.sum(axis=1, keepdims=True)
    xc = np.clip(x, c[0], c[-1])
    m = np.zeros((n, k))
    idx = np.clip(np.searchsorted(c, xc, side="right") - 1, 0, k - 2)
    w = (xc - c[idx]) / (c[idx + 1] - c[idx])
    m[np.arange(n), idx] = 1 - w
    m[np.arange(n), idx + 1] = w
    if shape == "crisp":
        hard = np.zeros_like(m)
        hard[np.arange(n), m.argmax(axis=1)] = 1.0
        return hard
    return m


def rule_strengths(level, vol, c_level, c_vol, shape="triangular"):
    a = memberships(level, c_level, shape)
    b = memberships(vol, c_vol, shape)
    return (a[:, :, None] * b[:, None, :]).reshape(len(level), -1)
