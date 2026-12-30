"""Shared pieces of the v2 study."""
import json
import os
import sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np
import pandas as pd

CODE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, CODE)
from src.evaluation.metrics import summarise               # noqa: E402
from src.models import adaptive as A2                      # noqa: E402
from src.models import calibrators as C                    # noqa: E402
from src.training import pipeline as P                     # noqa: E402

AGG = {"AggQT": (False, False, False), "AggLin": (False, True, False), "AggFuzz": (True, False, True),
       "TSK-agg-global": (True, True, False), "TSK-agg": (True, True, True)}   # (rules, linear, local)


def inputs(d, rules, linear):
    n = len(d["y"])
    phi = P.rules_for(d, {}) if rules else np.ones((n, 1))
    x = np.column_stack([np.ones(n), np.clip(d["z"], -3, 3)]) if linear else np.ones((n, 1))
    return phi, x


def v2_intervals(d, method, cfg, params, end):
    """Interval bounds for a v2 method with its parameter dictionary."""
    a = cfg["alpha"] / 2
    start, h = d["i_init"], d["h"]
    cut = lambda v: v[:end]
    qs = []
    for sign in (1, -1):
        s = cut(sign * d["s"])
        if method == "TSK-fixed":
            phi, x = inputs(d, True, True)
            psi = (phi[:, :, None] * x[:, None, :]).reshape(len(phi), -1)
            init = np.tile([1.0, 0.0, 0.0], phi.shape[1])
            q = C.fuzzy_tracker(s, a, start, h, params["eta"], cut(psi), init)
        elif method == "TSK-imbalance":
            phi, x = inputs(d, True, True)
            q = A2.imbalance_tracker(s, a, start, h, cut(phi), cut(x), params["eta0"], params["kappa"],
                                     params["lam"])
        elif method in ("Betting", "Betting-pooled"):
            phi, _ = inputs(d, True, False)
            q = A2.betting_tracker(s, a, start, h, cut(phi), interleave=method == "Betting")
        else:
            rules, linear, local = AGG["TSK-agg" if method == "TSK-avg" else method]
            phi, x = inputs(d, rules, linear)
            q = A2.agg_tracker(s, a, start, h, cut(phi), cut(x), params["beta"], params["share"], local)
        qs.append(q)
    pred = cut(d["pred"])
    return P.finalise(pred - qs[1], pred + qs[0])


def score(d, cfg, lo, hi, i0, i1):
    mask = P.eval_mask(d, i0, i1)[: len(lo)]
    strata = {k: v[: len(lo)] for k, v in d["strata"].items()}
    return summarise(d["y"][: len(lo)], lo, hi, cfg["alpha"], strata, mask)


def stressed(d, date, factor=2.0):
    """Forecast errors multiplied by `factor` from `date` on (base forecasts unchanged)."""
    d2 = dict(d)
    y = d["y"].copy()
    i0 = int(np.searchsorted(d["index"], pd.Timestamp(date)))
    y[i0:] = np.maximum(d["pred"][i0:] + factor * (y[i0:] - d["pred"][i0:]), 0)
    d2["y"] = y
    P.add_context(d2)
    return d2, i0


def load_cfg():
    return json.load(open(os.path.join(CODE, "config", "config.json")))
