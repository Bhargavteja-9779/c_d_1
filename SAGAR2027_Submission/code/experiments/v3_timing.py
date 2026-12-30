"""Median time per two-sided interval (one core) for the proposed method and two reference calibrators."""
import json
import os
import time

import v2_common as V
import v3_data as D
import v3_external as E

cfg = dict(V.load_cfg(), splits=D.EIA_SPLITS)
raw, _ = D.load_eia()
d = V.P.prepare(raw, raw.columns[0], 1, cfg, seed=cfg["seeds"][0])
n, steps = len(d["y"]), len(d["y"]) - d["i_init"]
out = {}
for m in ("FuzzCal", "TSK-agg", "v3"):
    ts = []
    for _ in range(3):
        t0 = time.perf_counter()
        E.intervals(d, cfg, m, n, {})
        ts.append(time.perf_counter() - t0)
    out[m] = sorted(ts)[1] / steps * 1e6
json.dump(out, open(os.path.join(E.OUT, "timing.json"), "w"), indent=1)
print({k: round(v, 1) for k, v in out.items()})
