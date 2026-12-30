"""Internal values of the full method at one hour, for the pictures inside the architecture figure.

Rule: the US load series of the example week (largest by mean output), horizon 24 h, Wednesday 5 April 2023 18:00 UTC,
upper tail. The frozen method is run unchanged; its state is only read. The script checks that the interval rebuilt
from the recorded values equals the one in results/v3/example_week.csv. Writes results/v3/example_state.json.
"""
import json
import os

import v2_common as V
import numpy as np
import pandas as pd
import v3_common as W
import v3_data as D
import v3_external as E

from src.models.fuzzy import memberships
from src.training import pipeline as P

SERIES, HOUR = "load_PJM", "2023-04-05 18:00:00"
OUT = os.path.join(W.RESULTS, "v3")


def run():
    raw, _ = D.load_eia()
    cfg = dict(V.load_cfg(), splits=D.EIA_SPLITS)
    d = V.P.prepare(raw, SERIES, 24, cfg, seed=cfg["seeds"][0])
    index = pd.DatetimeIndex(d["index"])
    T = int(index.get_loc(pd.Timestamp(HOUR)))
    week = slice(int(index.get_loc(pd.Timestamp("2023-04-03"))), int(index.get_loc(pd.Timestamp("2023-04-10"))))
    seen, original = [], W.A2._online

    def spy(n, start, h, issue, observe):
        """Same loop as the original; copies the closure variables of the issuing function when hour T is issued."""
        cells = dict(zip(issue.__code__.co_freevars, issue.__closure__ or ()))

        def wrapped(t):
            q = issue(t)
            if t == T:
                state = {"q": q}
                if "theta" in cells:
                    state["weights"] = cells["weights"].cell_contents().copy()
                    state["expert_q_t"] = cells["expert_q"].cell_contents[t].copy()
                    state["expert_q"] = cells["expert_q"].cell_contents      # filled further as the run goes on
                if "c" in cells:
                    state["c"] = cells["c"].cell_contents.copy()
                seen.append(state)
            return q

        return original(n, start, h, wrapped, observe)

    W.A2._online = spy
    try:
        lo, hi = E.intervals(d, cfg, "v3", len(d["y"]), {})
    finally:
        W.A2._online = original
    base_up, base_lo, corr_up, corr_lo = seen                      # order of calls: two tails, then two corrections

    phi = V.P.rules_for(d, {})
    init = slice(d["i_train"], d["i_init"])
    act = d["active"][init]
    centres = [P.centres(d[k][init][act], 3) for k in ("level", "vol")]
    value = [float(d[k][T]) for k in ("level", "vol")]
    member = [memberships(np.array([v]), c, "triangular")[0] for v, c in zip(value, centres)]
    scale = float(d["scale"])
    bound = 2 * float(np.nanmax(np.abs(d["s"][init])))
    qb = float(np.clip(base_up["q"], -bound, bound))
    q_up = qb + float(corr_up["q"])
    pred = float(d["pred"][T])

    ref = pd.read_csv(os.path.join(OUT, "example_week.csv"), parse_dates=["time"])
    ref = ref[(ref.series == SERIES) & (ref.time == pd.Timestamp(HOUR))].iloc[0]
    assert abs((pred + q_up) * scale - ref.v3_hi) < 1.0, ((pred + q_up) * scale, ref.v3_hi)
    assert abs(float(hi[T]) * scale - ref.v3_hi) < 1.0 and abs(float(lo[T]) * scale - ref.v3_lo) < 1.0

    gw = lambda v: (np.asarray(v, float) * scale / 1000).round(4).tolist()
    state = {
        "series": SERIES, "hour_utc": HOUR, "units": "GW",
        "centres_level": gw(centres[0]), "centres_error": gw(centres[1]),
        "level": gw(value[0]), "error": gw(value[1]),
        "member_level": member[0].round(4).tolist(), "member_error": member[1].round(4).tolist(),
        "phi": phi[T].round(4).tolist(),
        "weights": base_up["weights"].round(5).tolist(),
        "mixed_weights": (phi[T] @ base_up["weights"]).round(5).tolist(),
        "expert_margin_week": gw(base_up["expert_q"][week].T),
        "base_margin": gw(qb), "correction": gw(corr_up["q"]), "margin_up": gw(q_up),
        "rule_corrections": gw(corr_up["c"]), "forecast": gw(pred), "observed": gw(d["y"][T]),
        "interval": [float(ref.v3_lo) / 1000, float(ref.v3_hi) / 1000],
    }
    json.dump(state, open(os.path.join(OUT, "example_state.json"), "w"), indent=1)
    print({k: v for k, v in state.items() if k not in ("expert_margin_week", "weights")})


if __name__ == "__main__":
    run()
