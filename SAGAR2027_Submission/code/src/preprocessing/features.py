"""Leakage-free features: a forecast for time t uses only observations up to t-h."""
import numpy as np
import pandas as pd


def normalise(y, splits):
    """Scale by the 99.5th percentile of the TRAINING period only; forward-fill gaps <= 3 h."""
    scale = y[splits["train_start"]:splits["train_end"]].iloc[:-1].quantile(0.995)
    return (y / scale).ffill(limit=3), float(scale)


def build_features(y, h):
    X = {}
    for k in [0, 1, 2, 3, 5, 11, 23]:
        X[f"lag_{h + k}"] = y.shift(h + k)
    for k in [24, 48, 168]:
        if k >= h:
            X[f"season_{k}"] = y.shift(k)
    past = y.shift(h)
    X["roll_mean_24"] = past.rolling(24, min_periods=12).mean()
    X["roll_std_24"] = past.rolling(24, min_periods=12).std()
    X["roll_mean_168"] = past.rolling(168, min_periods=84).mean()
    t = y.index
    for name, val, period in [("hour", t.hour, 24), ("doy", t.dayofyear, 365.25), ("dow", t.dayofweek, 7)]:
        X[f"{name}_sin"] = np.sin(2 * np.pi * val / period)
        X[f"{name}_cos"] = np.cos(2 * np.pi * val / period)
    return pd.DataFrame(X, index=t)


def active_mask(y, kind, splits):
    """For solar, score daylight hours only, defined from TRAINING climatology (known in advance)."""
    if kind != "solar":
        return np.ones(len(y), dtype=bool)
    tr = y[splits["train_start"]:splits["train_end"]].iloc[:-1]
    clim = tr.groupby([tr.index.month, tr.index.hour]).mean()
    table = clim.unstack(0).reindex(columns=range(1, 13))
    seen = [m for m in table.columns if table[m].notna().any()]
    for m in set(table.columns) - set(seen):          # months absent from training: use the nearest months
        dist = {k: min(abs(k - m), 12 - abs(k - m)) for k in seen}
        table[m] = table[[k for k in seen if dist[k] == min(dist.values())]].mean(axis=1)
    clim = table.unstack()                            # indexed by (month, hour)
    keys = pd.MultiIndex.from_arrays([y.index.month, y.index.hour])
    return (clim.reindex(keys).to_numpy() > 0.01)
