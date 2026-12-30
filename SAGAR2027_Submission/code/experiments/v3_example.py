"""Illustrative week for the paper and talk: day-ahead 90 % intervals of the frozen methods.

Rule, fixed before plotting: the largest US load, solar and wind series by mean output among those included, horizon
24 h, the first full Monday-to-Sunday week of April 2023. Illustration only, chosen after the tests were run.
Writes results/v3/example_week.csv (MW) and example_year.json (coverage and score over the whole of 2023).
"""
import json
import os

import v2_common as V
import pandas as pd
import v3_common as W
import v3_data as D
import v3_external as E

WEEK = ("2023-04-03", "2023-04-09")
OUT = os.path.join(W.RESULTS, "v3")


def main():
    raw, table = D.load_eia()
    used = table[table.included]
    top = {k: f"{k}_{g.loc[g.mean_mw.idxmax()].ba}" for k, g in used.groupby("kind")}
    cfg = dict(V.load_cfg(), splits=D.EIA_SPLITS)
    weeks, year = [], {}
    for kind, name in top.items():
        d = V.P.prepare(raw, name, 24, cfg, seed=cfg["seeds"][0])
        cache = {}
        frame = pd.DataFrame({"y": d["y"], "pred": d["pred"]}, index=pd.DatetimeIndex(d["index"], name="time"))
        year[kind] = {"series": name}
        for m in ("SCP", "v3"):
            lo, hi = E.intervals(d, cfg, m, len(d["y"]), cache)
            r = V.score(d, cfg, lo, hi, d["i_tune"], d["i_test"])
            year[kind][m] = {"coverage": r["coverage"], "winkler": r["winkler"]}
            frame[f"{m}_lo"], frame[f"{m}_hi"] = lo, hi
        week = (frame * d["scale"]).loc[WEEK[0]:WEEK[1] + " 23:00"].round(1)
        weeks.append(week.assign(kind=kind, series=name))
    pd.concat(weeks).to_csv(os.path.join(OUT, "example_week.csv"))
    json.dump(year, open(os.path.join(OUT, "example_year.json"), "w"), indent=1)
    print(json.dumps(year, indent=1))


if __name__ == "__main__":
    main()
