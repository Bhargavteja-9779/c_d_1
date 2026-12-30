"""External tests of PROTOCOL_v3.md with every method frozen: US balancing authorities and GEFCom2014."""
import json
import os
import sys
from multiprocessing import Pool

import v2_common as V
import numpy as np
import pandas as pd
import v3_common as W
import v3_data as D

OUT = os.path.join(W.RESULTS, "v3")
SEL = json.load(open(os.path.join(OUT, "selected_v3.json")))
FIXED = ["SCP", "KernelCP", "ACI", "QT", "LinQT", "FuzzCal"]
V2 = ["AggQT", "AggLin", "Betting", "TSK-agg"]
STRESS = ["ACI", "QT", "FuzzCal", "TSK-agg", "v3"]
G = {}


def intervals(d, cfg, method, end, cache):
    if method in FIXED:
        return V.P.intervals(d, method, W.V1PAR[method], cfg, end=end)
    if method in V2:
        return V.v2_intervals(d, method, cfg, W.V2SEL["params"][method], end)
    inputs, eta = SEL["inputs"], SEL["eta_c"]
    if method == "v3-correction-only":
        inputs = "none"
    if method == "v3-inputs-only":
        eta = 0.0
    if method == "v3-linear-base":                       # ablation: no rules in the base, rules only in correction
        p = W.V2SEL["params"]["AggLin"]
        phi, x = V.inputs(d, False, True)
        for name in W.INPUTS[inputs]:
            x = np.column_stack([x, W.extra_input(d, name)])
        q = [V.A2.agg_tracker((sign * d["s"])[:end], cfg["alpha"] / 2, d["i_init"], d["h"], phi[:end], x[:end],
                              p["beta"], p["share"], False) for sign in (1, -1)]
        return W.finish(d, cfg, q, eta, end)
    if inputs not in cache:
        cache[inputs] = W.base_offsets(d, cfg, inputs, end)
    return W.finish(d, cfg, cache[inputs], eta, end)


def evaluate(d, cfg, methods, periods, meta, stress_date=None):
    n = len(d["y"])
    cache, rows = {}, []
    for m in methods:
        lo, hi = intervals(d, cfg, m, n, cache)
        for period, (a, b) in periods.items():
            r = V.score(d, cfg, lo, hi, a, b)
            mask = V.P.eval_mask(d, a, b)
            real = np.abs(d["y"] - pd.Series(d["y"]).shift(d["h"]).to_numpy())
            top = mask & (real >= np.nanquantile(real[mask], 0.9))       # diagnostic only
            r["ramp_coverage"] = float(((d["y"] >= lo) & (d["y"] <= hi))[top].mean())
            r["base_nmae"] = float(np.abs(d["y"] - d["pred"])[mask].mean())
            rows.append({**meta, "method": m, "period": period, "scale_mw": d["scale"], **r})
    if stress_date:
        d2, k = V.stressed(d, stress_date)
        cache = {}
        for m in STRESS:
            lo, hi = intervals(d2, cfg, m, periods["test"][1], cache)
            r = V.score(d2, cfg, lo, hi, k, periods["test"][1])
            rows.append({**meta, "method": m, "period": "doubled", "scale_mw": d["scale"], **r})
    return rows


def _init_us(cfg, raw):
    G.update(cfg=cfg, raw=raw)


def us_job(job):
    cfg = G["cfg"]
    name, h = job
    d = V.P.prepare(G["raw"], name, h, cfg, seed=cfg["seeds"][0])
    periods = {"test": (d["i_tune"], d["i_test"]), "later": (d["i_test"], len(d["y"]))}
    methods = FIXED + V2 + ["v3", "v3-inputs-only", "v3-correction-only", "v3-linear-base"]
    return evaluate(d, cfg, methods, periods, {"series": name, "kind": d["kind"], "h": h}, "2023-07-01")


def _init_gef(cfg, data):
    G.update(cfg=cfg, data=data)


def gef_job(job):
    kind, name, h, weather = job
    cfg = dict(G["cfg"], splits=D.GEF_SPLITS[kind])
    power, wx = G["data"][kind]
    d = V.P.prepare(power[[name]], name, h, cfg, seed=cfg["seeds"][0], extra=wx[name] if weather else None)
    periods = {"test": (d["i_tune"], d["i_test"])}
    methods = ["SCP", "ACI", "QT", "FuzzCal", "Betting", "TSK-agg", "v3"]
    return evaluate(d, cfg, methods, periods, {"series": name, "kind": kind, "h": h, "weather": int(weather)})


def main(which, workers=4):
    cfg = V.load_cfg()
    if which == "us":
        raw, table = D.load_eia()
        table.to_csv(os.path.join(OUT, "us_series.csv"), index=False)
        cfg = dict(cfg, splits=D.EIA_SPLITS)
        jobs = [(c, h) for c in raw.columns for h in cfg["horizons"]]
        pool_args = dict(initializer=_init_us, initargs=(cfg, raw))
        fn = us_job
    else:
        data = D.load_gefcom()
        jobs = [(k, n, h, w) for k, (p, _) in data.items() for n in p.columns for h in cfg["horizons"]
                for w in (False, True)]
        pool_args = dict(initializer=_init_gef, initargs=(cfg, data))
        fn = gef_job
    print(which, len(jobs), "jobs", flush=True)
    rows = []
    with Pool(workers, **pool_args) as pool:
        for i, res in enumerate(pool.imap_unordered(fn, jobs, chunksize=1), 1):
            rows += res
            if i % 20 == 0:
                print(i, "done", flush=True)
    out = pd.DataFrame(rows).sort_values([c for c in ("series", "h", "weather", "method", "period") if c in rows[0]])
    out.to_csv(os.path.join(OUT, f"{which}_raw.csv"), index=False)
    print("finished", which, len(out), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
