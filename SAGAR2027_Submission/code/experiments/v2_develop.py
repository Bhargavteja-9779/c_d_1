"""Development stage of PROTOCOL_v2.md: design choices on data up to the end of 2018 only."""
import itertools
import json
import os
import sys
from multiprocessing import Pool

import v2_common as V
import pandas as pd
from src.data.loader import load_series

G = {}


def configs():
    out = [("TSK-fixed", {"eta": e}) for e in (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)]
    for m in V.AGG:
        out += [(m, {"beta": b, "share": s}) for b, s in itertools.product((0.2, 1.0, 5.0), (0.001, 0.01))]
    out += [("TSK-imbalance", {"eta0": e, "kappa": k, "lam": l})
            for e, k, l in itertools.product((0.01, 0.02, 0.05, 0.1), (0.25, 1.0, 4.0), (0.005, 0.02))]
    out += [("Betting", {})]
    return out


def extension():
    """Amendment 1: the aggregation optimum was on the grid edge, and the betting baseline was repaired."""
    out = [(m, {"beta": b, "share": s}) for m in V.AGG
           for b, s in ((0.0, 0.001), (0.05, 0.001), (0.2, 0.0001), (0.05, 0.0001))]
    return out + [("Betting", {})]


def _init(cfg, raw, chosen):
    G["cfg"], G["raw"], G["configs"] = cfg, raw, chosen


def task(job):
    cfg, raw = G["cfg"], G["raw"]
    name, h = job
    d = V.P.prepare(raw, name, h, cfg, seed=cfg["seeds"][0])
    end = d["i_tune"]
    d2, _ = V.stressed({**d}, "2018-07-01")
    v1 = json.load(open(os.path.join(V.CODE, "..", "results", "selected_params.json")))["all_tasks"]["FuzzCal"]
    rows = []
    for cond, data in (("clean", d), ("doubled", d2)):
        lo, hi = V.P.intervals(data, "FuzzCal", v1, cfg, end=end)
        ref = V.score(data, cfg, lo, hi, data["i_init"], end)["winkler"]
        for method, p in G["configs"]:
            lo, hi = V.v2_intervals(data, method, cfg, p, end)
            r = V.score(data, cfg, lo, hi, data["i_init"], end)
            rows.append({"series": name, "h": h, "condition": cond, "method": method, "params": json.dumps(p),
                         "winkler": r["winkler"], "coverage": r["coverage"], "rel": r["winkler"] / ref})
    return rows


def main(workers=4):
    cfg = V.load_cfg()
    raw = load_series(cfg)
    raw = raw[raw.index < cfg["splits"]["test_end"]]       # prepare() needs the columns; 2019 is never scored
    jobs = [(f"{k}_{c}", h) for k, m in cfg["series"].items() for c in m for h in cfg["horizons"]]
    out = os.path.join(V.CODE, "..", "results", "v2")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "development_2018.csv")
    extend = "--extend" in sys.argv
    with Pool(workers, initializer=_init, initargs=(cfg, raw, extension() if extend else configs())) as pool:
        rows = [r for res in pool.map(task, jobs, chunksize=1) for r in res]
    t = pd.DataFrame(rows)
    if extend:                                             # keep the diverging pooled betting rows on record
        old = pd.read_csv(path)
        old.loc[old.method == "Betting", "method"] = "Betting-pooled"
        t = pd.concat([old, t], ignore_index=True)
    t.to_csv(path, index=False)
    obj = t.groupby(["method", "params", "condition"]).rel.mean().unstack()
    obj["objective"] = 0.5 * (obj["clean"] + obj["doubled"])
    best = {m: (g.objective.idxmin()[1], g.loc[g.objective.idxmin()].to_dict())
            for m, g in obj.groupby(level=0) if m != "Betting-pooled"}
    proposed = min(("TSK-agg", "TSK-imbalance"), key=lambda m: best[m][1]["objective"])
    sel = {"proposed": proposed, "params": {m: json.loads(v[0]) for m, v in best.items()},
           "development": {m: v[1] for m, v in best.items()}}
    json.dump(sel, open(os.path.join(out, "selected_v2.json"), "w"), indent=1)
    print(json.dumps(sel, indent=1))


if __name__ == "__main__":
    main()
