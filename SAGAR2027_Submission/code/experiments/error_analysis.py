"""Where do intervals fail? Coverage by regime, ramp size and error direction (test 2019, seed 0)."""
import json
import os
import sys

import numpy as np
import pandas as pd

CODE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, CODE)
from src.data.loader import load_series          # noqa: E402
from src.training import pipeline as P           # noqa: E402

METHODS = ["SCP", "QT", "LinQT", "CrispQT", "FuzzCal"]


def run(cfg, outdir):
    params = json.load(open(os.path.join(outdir, "selected_params.json")))["all_tasks"]
    raw = load_series(cfg)
    rows = []
    for kind, m in cfg["series"].items():
        for cc in m:
            for h in cfg["horizons"]:
                d = P.prepare(raw, f"{kind}_{cc}", h, cfg, seed=cfg["seeds"][0])
                i0, i1 = d["i_tune"], d["i_test"]
                mask = P.eval_mask(d, i0, i1)[:i1]
                y = d["y"][:i1]
                # realised ramp: uses the outcome, so it is a DIAGNOSTIC only, never a method input
                real = np.abs(y - pd.Series(d["y"]).shift(h).to_numpy()[:i1])
                top = real >= np.nanquantile(real[mask], 0.9)
                reg = d["strata"]["regime"][:i1]
                for method in METHODS:
                    lo, hi = P.intervals(d, method, params[method], cfg, end=i1)
                    cov = (y >= lo) & (y <= hi)
                    add = lambda group, level, sel: rows.append(
                        {"series": d["name"], "kind": kind, "h": h, "method": method, "group": group,
                         "level": level, "n": int(sel.sum()), "covered": int(cov[sel].sum())})
                    add("all", 0, mask)
                    add("top10_realised_ramp", 1, mask & top)
                    add("top10_realised_ramp", 0, mask & ~top)
                    for g in range(9):
                        add("regime", g, mask & (reg == g))
                    for hour in range(24):
                        add("hour", hour, mask & (d["strata"]["hour"][:i1] == hour))
    pd.DataFrame(rows).to_csv(os.path.join(outdir, "error_analysis.csv"), index=False)


if __name__ == "__main__":
    run(json.load(open(os.path.join(CODE, "config", "config.json"))), os.path.join(CODE, "..", "results"))
