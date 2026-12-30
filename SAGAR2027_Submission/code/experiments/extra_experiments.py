"""Added in response to the internal review rounds.

(a) Step-size sensitivity on 2019 for all tracker variants (diagnostic; not used for selection).
(b) Competing explanation: is the gain just bias correction? A rolling-mean bias correction followed by
    a single quantile tracker (and by FuzzCal), with step size and window chosen on 2018 only.
"""
import json
import os
import sys
from multiprocessing import Pool

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np
import pandas as pd

CODE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, CODE)
from src.data.loader import load_series                    # noqa: E402
from src.evaluation.metrics import summarise               # noqa: E402
from src.training import pipeline as P                     # noqa: E402

TRACKERS = ["QT", "LinQT", "CrispQT", "FuzzCal"]
WINDOWS = [24, 168, 720]
# extends below and above the tuning grid so that each method's whole usable range is visible
SENSITIVITY_ETAS = [0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8]
G = {}


def _init(cfg, raw):
    G["cfg"], G["raw"] = cfg, raw


def corrected(d, window):
    """Shift the forecast by the mean of the last `window` residuals observed at issue time."""
    s = pd.Series(d["s"])
    valid = s.dropna()
    bias = valid.rolling(window, min_periods=6).mean().reindex(range(len(s))).ffill().shift(d["h"])
    bias = bias.fillna(0.0).to_numpy()
    d2 = dict(d)
    d2["pred"] = d["pred"] + bias
    d2["s"] = d["s"] - bias
    return d2


def score(d, lo, hi, i0, i1):
    mask = P.eval_mask(d, i0, i1)[: len(lo)]
    strata = {k: v[: len(lo)] for k, v in d["strata"].items()}
    return summarise(d["y"][: len(lo)], lo, hi, G["cfg"]["alpha"], strata, mask)


def task(job):
    cfg, raw = G["cfg"], G["raw"]
    name, h = job
    d = P.prepare(raw, name, h, cfg, seed=cfg["seeds"][0])
    sens, bc = [], []
    for eta in SENSITIVITY_ETAS:
        for m in TRACKERS:
            r = score(d, *P.intervals(d, m, eta, cfg, end=d["i_test"]), d["i_tune"], d["i_test"])
            sens.append({"series": name, "h": h, "method": m, "eta": eta, "winkler": r["winkler"],
                         "coverage": r["coverage"]})
    for w in WINDOWS:
        d2 = corrected(d, w)
        for eta in cfg["grids"]["eta"]:
            for m in ("QT", "FuzzCal"):
                lo, hi = P.intervals(d2, m, eta, cfg, end=d["i_test"])
                for period, (i0, i1) in {"tune2018": (d["i_init"], d["i_tune"]),
                                         "test2019": (d["i_tune"], d["i_test"])}.items():
                    r = score(d, lo, hi, i0, i1)
                    bc.append({"series": name, "h": h, "method": "BC-" + m, "window": w, "eta": eta,
                               "period": period, "winkler": r["winkler"], "coverage": r["coverage"],
                               "gap_heldout": r["gap_heldout"]})
    return sens, bc


def run(cfg, outdir, workers=4):
    raw = load_series(cfg)
    jobs = [(f"{k}_{c}", h) for k, m in cfg["series"].items() for c in m for h in cfg["horizons"]]
    with Pool(workers, initializer=_init, initargs=(cfg, raw)) as pool:
        res = pool.map(task, jobs, chunksize=1)
    sens = pd.DataFrame([r for s, _ in res for r in s])
    bc = pd.DataFrame([r for _, b in res for r in b])
    sens.to_csv(os.path.join(outdir, "sensitivity_2019.csv"), index=False)

    # select window and step size for the bias-corrected methods on 2018, relative to split CP as elsewhere
    tune = pd.read_csv(os.path.join(outdir, "tuning_2018.csv"))
    ref = tune[tune.method == "SCP"].set_index(["series", "h"]).winkler.rename("ref")
    t = bc[bc.period == "tune2018"].join(ref, on=["series", "h"])
    t = t.assign(rel=t.winkler / t.ref)
    rows = []
    for m, g in t.groupby("method"):
        w, eta = g.groupby(["window", "eta"]).rel.mean().idxmin()
        test = bc[(bc.period == "test2019") & (bc.method == m) & (bc.window == w) & (bc.eta == eta)]
        rows.append(test.assign(selected_window=w, selected_eta=eta))
    pd.concat(rows).to_csv(os.path.join(outdir, "bias_correction_2019.csv"), index=False)


if __name__ == "__main__":
    run(json.load(open(os.path.join(CODE, "config", "config.json"))), os.path.join(CODE, "..", "results"))
