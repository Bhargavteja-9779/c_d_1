"""Task preparation (data -> features -> base forecasts) and calibrator dispatch."""
import numpy as np
import pandas as pd

from ..models import base, calibrators as C
from ..models.fuzzy import centres, rule_strengths
from ..preprocessing.features import active_mask, build_features, normalise

# calibrator name -> (family, hyper-parameter grid name)
METHODS = {
    "SCP": ("scp", None), "RollingCP": ("rw", "rw_window"), "WeightedCP": ("wcp", "wcp_halflife"),
    "KernelCP": ("ksw", "ksw_bandwidth"), "ACI": ("aci", "aci_gamma"), "PID": ("pid", "eta"),
    "QT": ("qt", "eta"), "NormQT": ("nqt", "eta_normalised"), "CQR-QT": ("cqr", "eta"),
    "LinQT": ("linear", "eta"), "CrispQT": ("crisp", "eta"), "FuzzCal": ("fuzzy", "eta"),
}
ABLATIONS = {
    "Fz-level-only": ("fuzzy", "eta", {"n_vol": 1}), "Fz-vol-only": ("fuzzy", "eta", {"n_level": 1}),
    "Fz-gaussian": ("fuzzy", "eta", {"shape": "gaussian"}),
    "Fz-2x2": ("fuzzy", "eta", {"n_level": 2, "n_vol": 2}),
    "Fz-5x5": ("fuzzy", "eta", {"n_level": 5, "n_vol": 5}),
    "Fz-symmetric": ("fuzzy", "eta", {"symmetric": True}),
    "Fz-normalised": ("fuzzy", "eta", {"normalised": True}),
}


def prepare(raw, name, h, cfg, seed=0, model="lgbm", quantiles=False, extra=None):
    """Return a dict of aligned arrays for one (series, horizon) task."""
    sp = cfg["splits"]
    kind = name.split("_")[0]
    raw = raw[(raw.index >= sp["train_start"]) & (raw.index < sp["shift_end"])]
    y, scale = normalise(raw[name], sp)
    X = build_features(y, h)
    if extra is not None:                      # exogenous forecasts known at issue time (v3 weather inputs)
        X = X.join(extra)
    idx = y.index
    train = np.asarray(idx < pd.Timestamp(sp["train_end"]))
    pred = base.fit_predict(model, X, y, train, cfg, seed)
    yv = y.to_numpy(dtype=float)
    d = {"name": name, "kind": kind, "h": h, "index": idx, "y": yv, "pred": pred, "scale": scale,
         "active": active_mask(y, kind, sp)}
    if quantiles:
        d["qlo"] = base.fit_predict("lgbm_quantile", X, y, train, cfg, seed, cfg["alpha"] / 2)
        d["qhi"] = base.fit_predict("lgbm_quantile", X, y, train, cfg, seed, 1 - cfg["alpha"] / 2)
    for key, date in [("i_train", "train_end"), ("i_init", "init_end"), ("i_tune", "tune_end"),
                      ("i_test", "test_end")]:
        d[key] = int(np.searchsorted(idx, pd.Timestamp(sp[date])))
    add_context(d)
    return d


def add_context(d):
    """Residuals (out-of-sample only), regime variables known at issue time, and evaluation strata."""
    h, idx = d["h"], d["index"]
    s = d["y"] - d["pred"]
    s[~d["active"]] = np.nan
    s[: d["i_train"]] = np.nan            # never calibrate on in-sample residuals
    d["s"] = s
    valid = pd.Series(np.abs(s)).dropna()
    vol = valid.rolling(24, min_periods=6).mean().reindex(range(len(s))).ffill()
    d["vol"] = vol.shift(h).to_numpy()    # only residuals with index <= t-h
    d["level"] = d["pred"].copy()

    init = slice(d["i_train"], d["i_init"])
    z = np.column_stack([d["level"], d["vol"]])
    mu, sd = np.nanmean(z[init], axis=0), np.nanstd(z[init], axis=0) + 1e-9
    d["z"] = np.nan_to_num((z - mu) / sd)

    ramp = np.abs(d["pred"] - pd.Series(d["y"]).shift(h).to_numpy())
    edges = np.nanquantile(ramp[init][d["active"][init]], [0.2, 0.4, 0.6, 0.8])
    lv = rules_for(d, {"shape": "crisp"}).argmax(axis=1)
    d["strata"] = {"hour": np.asarray(idx.hour), "month": np.asarray(idx.month),
                   "ramp": np.searchsorted(edges, np.nan_to_num(ramp)), "regime": lv}


def rules_for(d, opts, n_level=3, n_vol=3):
    init = slice(d["i_train"], d["i_init"])
    act = d["active"][init]
    cl = centres(d["level"][init][act], opts.get("n_level", n_level))
    cv = centres(d["vol"][init][act], opts.get("n_vol", n_vol))
    return rule_strengths(d["level"], d["vol"], cl, cv, opts.get("shape", "triangular"))


def _one_sided(d, family, s, a, param, cfg, start, opts, mu, z):
    h, fx = d["h"], cfg["fixed"]
    if family == "scp":
        return C.split_cp(s, a, start, h)
    if family == "rw":
        return C.rolling_cp(s, a, start, h, int(param))
    if family == "wcp":
        return C.weighted_cp(s, a, start, h, param, fx["window"])
    if family == "ksw":
        return C.kernel_cp(s, a, start, h, param, fx["window"], z)
    if family == "aci":
        return C.aci(s, a, start, h, param, fx["aci_window"])
    if family == "pid":
        return C.pid_tracker(s, a, start, h, param)
    init = [1, 0, 0] if family == "linear" else None
    return C.fuzzy_tracker(s, a, start, h, param, mu, init)


def intervals(d, method, param, cfg, alpha=None, end=None, z=None, s=None):
    """Lower/upper interval bounds (normalised units) for target times in [i_init, end)."""
    spec = METHODS.get(method) or ABLATIONS[method]
    family = spec[0]
    opts = spec[2] if len(spec) > 2 else {}
    alpha = alpha or cfg["alpha"]
    start, end = d["i_init"], end or len(d["y"])
    cut = lambda v: v[:end]
    a = alpha / 2
    s = d["s"] if s is None else s
    z = d["z"] if z is None else z
    pred = d["pred"]

    mu = None
    if family in ("qt", "nqt", "cqr"):
        mu = np.ones((len(pred), 1))
    elif family == "linear":                                  # same inputs, no fuzzy partition
        mu = np.column_stack([np.ones(len(pred)), np.clip(d["z"], -3, 3)])
    elif family == "crisp":
        mu = rules_for(d, {"shape": "crisp"})
    elif family == "fuzzy":
        mu = rules_for(d, opts)
    if family in ("fuzzy", "crisp") and z is not d["z"]:     # robustness: noisy regime inputs
        mu = noisy_rules(d, z, "crisp" if family == "crisp" else opts.get("shape", "triangular"))

    centre_lo = centre_hi = pred
    s_hi, s_lo = s, -s
    sigma = 1.0
    if family == "nqt" or opts.get("normalised"):
        vol = d["vol"]
        floor = 0.1 * np.nanmedian(vol[d["i_train"]: d["i_init"]]) + 1e-6
        sigma = np.nan_to_num(vol, nan=np.nanmedian(vol)) + floor
        s_hi, s_lo = s / sigma, -s / sigma
    if family == "cqr":
        centre_lo, centre_hi = d["qlo"], d["qhi"]
        missing = np.isnan(s)
        s_hi = np.where(missing, np.nan, d["y"] - d["qhi"])
        s_lo = np.where(missing, np.nan, d["qlo"] - d["y"])

    args = (param, cfg, start, opts, None if mu is None else cut(mu), cut(z))
    if opts.get("symmetric"):
        q = _one_sided(d, family, cut(np.abs(s_hi)), alpha, *args)
        q_hi = q_lo = q
    else:
        q_hi = _one_sided(d, family, cut(s_hi), a, *args)
        q_lo = _one_sided(d, family, cut(s_lo), a, *args)
    sg = sigma if np.isscalar(sigma) else cut(sigma)
    lo = cut(centre_lo) - q_lo * sg
    hi = cut(centre_hi) + q_hi * sg
    return finalise(lo, hi)


def noisy_rules(d, z, shape):
    init = slice(d["i_train"], d["i_init"])
    raw = np.column_stack([d["level"], d["vol"]])
    mu_, sd = np.nanmean(raw[init], axis=0), np.nanstd(raw[init], axis=0) + 1e-9
    noisy = z * sd + mu_
    act = d["active"][init]
    cl = centres(d["level"][init][act], 3)
    cv = centres(d["vol"][init][act], 3)
    return rule_strengths(noisy[:, 0], noisy[:, 1], cl, cv, shape)


def finalise(lo, hi):
    """Repair crossed bounds and apply the physical bound generation/load >= 0 (all methods alike)."""
    crossed = lo > hi
    mid = (lo + hi) / 2
    lo = np.where(crossed, mid, lo)
    hi = np.where(crossed, mid, hi)
    return np.maximum(lo, 0.0), np.maximum(hi, 0.0)


def eval_mask(d, i0, i1):
    m = np.zeros(len(d["y"]), dtype=bool)
    m[i0:i1] = True
    return m & d["active"] & ~np.isnan(d["y"]) & ~np.isnan(d["pred"])
