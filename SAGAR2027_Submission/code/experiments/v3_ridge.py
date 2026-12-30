"""Post-hoc check for test A: the same frozen calibrators on a ridge base forecaster (2023)."""
import json
import os
from multiprocessing import Pool

import v2_common as V
import numpy as np
import pandas as pd
import v3_data as D
import v3_external as E
from scipy import stats

METHODS = ["ACI", "FuzzCal", "Betting", "TSK-agg", "v3-inputs-only", "v3"]


def job(j):
    cfg = E.G["cfg"]
    name, h = j
    d = V.P.prepare(E.G["raw"], name, h, cfg, seed=cfg["seeds"][0], model="ridge")
    cut = d["i_test"]                                     # nothing after 2023 is needed
    return E.evaluate(d, cfg, METHODS, {"test": (d["i_tune"], cut)}, {"series": name, "kind": d["kind"], "h": h})


def main():
    cfg = V.load_cfg()
    raw, _ = D.load_eia()
    raw = raw[raw.index < D.EIA_SPLITS["test_end"]]
    cfg = dict(cfg, splits=D.EIA_SPLITS)
    jobs = [(c, h) for c in raw.columns for h in cfg["horizons"]]
    with Pool(4, initializer=E._init_us, initargs=(cfg, raw)) as pool:
        t = pd.DataFrame([r for res in pool.map(job, jobs, chunksize=1) for r in res])
    t.to_csv(os.path.join(E.OUT, "us_ridge.csv"), index=False)
    s = t.groupby(["method", "series"]).winkler.mean()
    print("ridge base nMAE by kind", t[t.method == "v3"].groupby("kind").base_nmae.mean().round(3).to_dict())
    for a, b in (("TSK-agg", "FuzzCal"), ("TSK-agg", "Betting"), ("v3", "TSK-agg"), ("v3", "ACI")):
        x, y = s[a], s[b]
        print(a, "vs", b, "median %+.2f%%" % np.median((x / y - 1) * 100), int((x < y).sum()), len(x),
              "p %.1e" % stats.wilcoxon(x - y).pvalue)


if __name__ == "__main__":
    main()
