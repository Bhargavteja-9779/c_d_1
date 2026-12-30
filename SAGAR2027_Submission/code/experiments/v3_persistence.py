"""Post-hoc check: is the US base forecaster better than persistence (the value h hours earlier)?

Mean absolute error over the scored hours of 2023, in units of the training 99.5th percentile, for every US series and
horizon. Writes results/v3/persistence.csv.
"""
import os

import v2_common as V
import numpy as np
import pandas as pd
import v3_common as W
import v3_data as D

OUT = os.path.join(W.RESULTS, "v3")


def main():
    raw, table = D.load_eia()
    cfg = dict(V.load_cfg(), splits=D.EIA_SPLITS)
    rows = []
    for name in raw.columns:
        for h in cfg["horizons"]:
            d = V.P.prepare(raw, name, h, cfg, seed=cfg["seeds"][0])
            mask = V.P.eval_mask(d, d["i_tune"], d["i_test"])
            y = pd.Series(d["y"])
            rows.append({"series": name, "kind": name.split("_")[0], "h": h,
                         "model_mae": float(np.abs(y.to_numpy() - d["pred"])[mask].mean()),
                         "persistence_mae": float(np.abs(y - y.shift(h))[mask].mean())})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "persistence.csv"), index=False)
    print(out.groupby(["kind", "h"])[["model_mae", "persistence_mae"]].mean().round(3))


if __name__ == "__main__":
    main()
