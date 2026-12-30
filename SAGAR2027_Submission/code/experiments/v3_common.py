"""Shared pieces of the v3 study: extra rule inputs and the correction layer on top of the v2 calibrator."""
import json
import os

import v2_common as V
import numpy as np
import pandas as pd

from src.models import adaptive as A2

# names of the candidate extra inputs; all use only information available when the forecast is issued
INPUTS = {"none": [], "change": ["change"], "abs_change": ["abs_change"], "ramp": ["ramp"],
          "change_ramp": ["change", "ramp"]}
RESULTS = os.path.join(V.CODE, "..", "results")
V2SEL = json.load(open(os.path.join(RESULTS, "v2", "selected_v2.json")))
V1PAR = json.load(open(os.path.join(RESULTS, "selected_params.json")))["all_tasks"]


def extra_input(d, name):
    y, h = pd.Series(d["y"]), d["h"]
    if name == "ramp":
        v = d["pred"] - y.shift(h).to_numpy()                     # forecast change from the last observation
    else:
        v = (y.shift(h) - y.shift(h + 3)).to_numpy()             # observed change over the last 3 known hours
        v = np.abs(v) if name == "abs_change" else v
    init = v[d["i_train"]: d["i_init"]]
    z = (v - np.nanmean(init)) / (np.nanstd(init) + 1e-9)
    return np.clip(np.nan_to_num(z), -3, 3)


def base_offsets(d, cfg, inputs, end):
    """The v2 calibrator, optionally with extra consequent inputs. Returns [upper, lower] offsets."""
    p = V2SEL["params"]["TSK-agg"]
    phi, x = V.inputs(d, True, True)
    for name in INPUTS[inputs]:
        x = np.column_stack([x, extra_input(d, name)])
    return [A2.agg_tracker((sign * d["s"])[:end], cfg["alpha"] / 2, d["i_init"], d["h"], phi[:end], x[:end],
                           p["beta"], p["share"]) for sign in (1, -1)]


def finish(d, cfg, offsets, eta_c, end):
    """Apply the correction layer (eta_c = 0: none) and turn offsets into interval bounds."""
    q = list(offsets)
    if eta_c:
        phi = V.P.rules_for(d, {})[:end]
        for k, sign in enumerate((1, -1)):
            s = (sign * d["s"])[:end]
            bound = 2 * np.nanmax(np.abs(s[d["i_train"]: d["i_init"]]))
            q[k] = A2.corrected_tracker(s, cfg["alpha"] / 2, d["i_init"], d["h"], phi, q[k], eta_c, bound)
    pred = d["pred"][:end]
    return V.P.finalise(pred - q[1], pred + q[0])
