"""Post-hoc robustness check: does the confirmation result depend on the base forecaster? (2019, seed 0)"""
import json
import os
from multiprocessing import Pool

import v2_common as V
import numpy as np
import pandas as pd
import v2_confirm as F
from scipy import stats

from src.data.loader import load_series

METHODS = ["FuzzCal", "LinQT", "AggQT", "Betting", "AggLin", "TSK-agg"]


def job(j):
    cfg, raw = F.G["cfg"], F.G["raw"]
    name, h, model = j
    d = V.P.prepare(raw, name, h, cfg, seed=cfg["seeds"][0], model=model)
    i0, i1 = d["i_tune"], d["i_test"]
    mask = V.P.eval_mask(d, i0, i1)[:i1]
    nmae = float(np.abs(d["y"][:i1] - d["pred"][:i1])[mask].mean())
    return [{"model": model, "series": name, "kind": d["kind"], "h": h, "method": m, "base_nmae": nmae,
             **V.score(d, cfg, *F.intervals(d, m, end=i1), i0, i1)} for m in METHODS]


def main():
    cfg = V.load_cfg()
    sel = json.load(open(os.path.join(F.OUT, "selected_v2.json")))
    v1 = json.load(open(os.path.join(V.CODE, "..", "results", "selected_params.json")))["all_tasks"]
    inc = pd.read_csv(os.path.join(F.OUT, "confirmation_series.csv"))
    inc = inc[inc.included]
    cfg = dict(cfg, series={k: dict(zip(g.country, g["column"])) for k, g in inc.groupby("kind")})
    raw = load_series(cfg)
    jobs = [(f"{k}_{c}", h, mdl) for k, m in cfg["series"].items() for c in m for h in cfg["horizons"]
            for mdl in ("ridge", "mlp")]
    with Pool(4, initializer=F._init, initargs=(cfg, raw, v1, sel)) as pool:
        t = pd.DataFrame([r for res in pool.map(job, jobs, chunksize=1) for r in res])
    t.to_csv(os.path.join(F.OUT, "confirmation_forecasters.csv"), index=False)
    for mdl, g in t.groupby("model"):
        s = g.groupby(["method", "series"]).winkler.mean()
        print(mdl, "base nMAE", round(g.base_nmae.mean(), 4), g.groupby("method").winkler.mean().round(4).to_dict())
        for m in METHODS[:-1]:
            a, b = s["TSK-agg"], s[m]
            print("   vs %-8s median %+.2f%% wins %d/%d p %.2g" %
                  (m, np.median((a / b - 1) * 100), (a < b).sum(), len(a), stats.wilcoxon(a - b).pvalue))


if __name__ == "__main__":
    main()
