"""Base-forecast accuracy on the confirmation series, and an independent recomputation of stored results."""
import json
import os
from multiprocessing import Pool

import v2_common as V
import numpy as np
import pandas as pd
import v2_confirm as F
from scipy import stats

from src.data.loader import load_series


def base_row(job):
    cfg, raw = F.G["cfg"], F.G["raw"]
    name, h = job
    d = V.P.prepare(raw, name, h, cfg, seed=cfg["seeds"][0])
    mask = V.P.eval_mask(d, d["i_tune"], d["i_test"])[: d["i_test"]]
    y, p = d["y"][: d["i_test"]], d["pred"][: d["i_test"]]
    lag = pd.Series(d["y"]).shift(1 if h == 1 else 24).to_numpy()[: d["i_test"]]
    return {"series": name, "kind": d["kind"], "h": h, "scale_mw": d["scale"],
            "nmae": float(np.abs(y - p)[mask].mean()), "persistence_nmae": float(np.nanmean(np.abs(y - lag)[mask])),
            "bias": float((y - p)[mask].mean()), "n_test": int(mask.sum())}


def main():
    cfg = V.load_cfg()
    sel = json.load(open(os.path.join(F.OUT, "selected_v2.json")))
    sel["params"]["TSK-avg"] = {"beta": 0.0, "share": 0.001}
    v1 = json.load(open(os.path.join(V.CODE, "..", "results", "selected_params.json")))["all_tasks"]
    inc = pd.read_csv(os.path.join(F.OUT, "confirmation_series.csv"))
    inc = inc[inc.included]
    cfg = dict(cfg, series={k: dict(zip(g.country, g["column"])) for k, g in inc.groupby("kind")})
    raw = load_series(cfg)
    jobs = [(f"{k}_{c}", h) for k, m in cfg["series"].items() for c in m for h in cfg["horizons"]]
    with Pool(4, initializer=F._init, initargs=(cfg, raw, v1, sel)) as pool:
        base = pd.DataFrame(pool.map(base_row, jobs))
        redo = pool.map(F.job, [(n, h, cfg["seeds"][s]) for n, h, s in
                                [("load_AT", 24, 0), ("wind_NO", 1, 0), ("solar_PT", 24, 3)]])
    base.to_csv(os.path.join(F.OUT, "confirmation_base.csv"), index=False)

    stored = pd.read_csv(os.path.join(F.OUT, "confirmation_raw.csv"))
    new = pd.DataFrame([r for res in redo for r in res[0]])
    key = ["series", "h", "seed", "method", "period"]
    m = new.merge(stored, on=key, suffixes=("_new", "_old"))
    assert len(m) == len(new)
    diff = max(float(np.abs(m[f"{c}_new"] - m[f"{c}_old"]).max()) for c in ("coverage", "width", "winkler"))
    print("recomputed rows:", len(m), "max abs difference:", diff)

    # primary test recomputed with a separate code path
    t = stored[stored.period == "test2019"].groupby(["method", "series"]).winkler.mean()
    for other in ("FuzzCal", "AggQT", "Betting"):
        a, b = t["TSK-agg"], t[other]
        print(other, "median %.3f%%" % np.median((a / b - 1) * 100), "wins", int((a < b).sum()),
              "p %.2e" % stats.wilcoxon(a - b).pvalue)
    per = (t["TSK-agg"] / t["FuzzCal"] - 1) * 100
    print("per-series change vs FuzzCal: min %.2f max %.2f" % (per.min(), per.max()))
    print(per[per > 0].round(2).to_dict())
    print(base.groupby(["kind", "h"])[["nmae", "persistence_nmae", "bias"]].mean().round(4))
    print(base.sort_values("nmae", ascending=False).head(4).to_string(index=False))


if __name__ == "__main__":
    main()
