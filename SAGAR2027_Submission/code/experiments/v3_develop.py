"""Choose the extra inputs and correction step on 2018 data of all 55 European series (all already seen)."""
import json
import os
from multiprocessing import Pool

import v2_common as V
import numpy as np
import pandas as pd
import v3_common as W

from src.data.loader import load_series

ETAS = (0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1)
OUT = os.path.join(W.RESULTS, "v3")
G = {}


def full_config():
    """v1 series plus the v2 confirmation series."""
    cfg = V.load_cfg()
    inc = pd.read_csv(os.path.join(W.RESULTS, "v2", "confirmation_series.csv"))
    series = {k: dict(v) for k, v in cfg["series"].items()}
    for r in inc[inc.included].itertuples():
        series[r.kind][r.country] = r.column
    return dict(cfg, series=series)


def _init(cfg, raw):
    G.update(cfg=cfg, raw=raw)


def task(job):
    cfg, raw = G["cfg"], G["raw"]
    name, h = job
    d = V.P.prepare(raw, name, h, cfg, seed=cfg["seeds"][0])
    end = d["i_tune"]
    d2, _ = V.stressed(dict(d), "2018-07-01")
    rows = []
    for cond, data in (("clean", d), ("doubled", d2)):
        lo, hi = V.P.intervals(data, "FuzzCal", W.V1PAR["FuzzCal"], cfg, end=end)
        ref = V.score(data, cfg, lo, hi, data["i_init"], end)["winkler"]
        for inputs in W.INPUTS:
            offsets = W.base_offsets(data, cfg, inputs, end)
            for eta in ETAS:
                r = V.score(data, cfg, *W.finish(data, cfg, offsets, eta, end), data["i_init"], end)
                rows.append({"series": name, "h": h, "condition": cond, "inputs": inputs, "eta_c": eta,
                             "rel": r["winkler"] / ref, "coverage": r["coverage"], "gap_regime": r["gap_regime"],
                             "gap_heldout": r["gap_heldout"]})
    return rows


def main(workers=4):
    cfg = full_config()
    raw = load_series(cfg)
    raw = raw[raw.index < cfg["splits"]["test_end"]]
    jobs = [(f"{k}_{c}", h) for k, m in cfg["series"].items() for c in m for h in cfg["horizons"]]
    os.makedirs(OUT, exist_ok=True)
    with Pool(workers, initializer=_init, initargs=(cfg, raw)) as pool:
        t = pd.DataFrame([r for res in pool.map(task, jobs, chunksize=1) for r in res])
    t.to_csv(os.path.join(OUT, "development_2018.csv"), index=False)
    m = t.groupby(["inputs", "eta_c", "condition"])[["rel", "gap_regime", "gap_heldout", "coverage"]].mean()
    obj = m.groupby(["inputs", "eta_c"]).mean()                  # average of clean and doubled
    # step 1: inputs with the best score, no correction layer
    inputs = obj.xs(0.0, level="eta_c").rel.idxmin()
    # step 2: most even regime coverage among correction steps costing at most 1 % in score
    c = obj.loc[inputs]
    ok = c[c.rel <= 1.01 * c.loc[0.0, "rel"]]
    eta = float(ok.gap_regime.idxmin())
    sel = {"inputs": inputs, "eta_c": eta, "n_series": len(jobs) // 2}
    json.dump(sel, open(os.path.join(OUT, "selected_v3.json"), "w"), indent=1)
    print(obj.round(4).to_string())
    print(json.dumps(sel))


if __name__ == "__main__":
    main()
