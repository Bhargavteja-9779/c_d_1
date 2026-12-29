"""Interval metrics. Coverage, width, Winkler (interval) score and conditional-coverage gaps."""
import numpy as np


def winkler(y, lo, hi, alpha):
    return (hi - lo) + 2 / alpha * np.maximum(lo - y, 0) + 2 / alpha * np.maximum(y - hi, 0)


def group_gap(cov, groups, target, min_count=50):
    """Count-weighted mean |coverage - target| over groups, and the lowest group coverage."""
    gaps, weights, worst = [], [], 1.0
    for g in np.unique(groups):
        m = groups == g
        if m.sum() < min_count:
            continue
        c = cov[m].mean()
        gaps.append(abs(c - target))
        weights.append(m.sum())
        worst = min(worst, c)
    return float(np.average(gaps, weights=weights)), float(worst)


def local_coverage_error(cov, target, window=168):
    if len(cov) < window:
        return float("nan")
    cs = np.concatenate([[0.0], np.cumsum(cov)])
    roll = (cs[window:] - cs[:-window]) / window
    return float(np.abs(roll - target).mean())


def summarise(y, lo, hi, alpha, strata, mask):
    y, lo, hi = y[mask], lo[mask], hi[mask]
    cov = ((y >= lo) & (y <= hi)).astype(float)
    target = 1 - alpha
    out = {"n": int(mask.sum()), "coverage": float(cov.mean()), "width": float((hi - lo).mean()),
           "winkler": float(winkler(y, lo, hi, alpha).mean()),
           "lower_miss": float((y < lo).mean()), "upper_miss": float((y > hi).mean()),
           "lce168": local_coverage_error(cov, target)}
    for name, g in strata.items():
        out[f"gap_{name}"], out[f"worst_{name}"] = group_gap(cov, g[mask], target)
    held = ["hour", "month", "ramp"]
    out["gap_heldout"] = float(np.mean([out[f"gap_{h}"] for h in held]))
    return out
