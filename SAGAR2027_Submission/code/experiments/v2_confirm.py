"""Confirmation stage of PROTOCOL_v2.md: frozen methods on series not used in the original study."""
import json
import os
import re
import time
from multiprocessing import Pool

import v2_common as V
import numpy as np
import pandas as pd
from scipy import stats

from src.data.loader import data_path, ensure_data, load_series
from src.evaluation.metrics import winkler
from src.statistics import tests as T

OUT = os.path.join(V.CODE, "..", "results", "v2")
ABLATIONS = ["TSK-fixed", "TSK-avg", "AggLin", "AggFuzz", "TSK-agg-global", "TSK-agg", "TSK-imbalance"]
CORE = ["SCP", "KernelCP", "ACI", "QT", "LinQT", "CrispQT", "FuzzCal", "AggQT", "Betting", "TSK-fixed",
        "AggLin"]
G = {}


def select_series(cfg):
    """Unused country-level series passing the protocol's completeness and size filters."""
    ensure_data(cfg)
    cols = pd.read_csv(data_path(), nrows=0).columns
    found = {}
    pattern = r"^([A-Z]{2})_(load_actual_entsoe_transparency|wind_generation_actual|" \
              r"wind_onshore_generation_actual|solar_generation_actual)$"
    for c in cols:
        m = re.match(pattern, c)
        if m:
            kind = m.group(2).split("_")[0]
            key = (kind, m.group(1))
            if key not in found or m.group(2) == "wind_generation_actual":
                found[key] = c
    used = {(k, cc) for k, m in cfg["series"].items() for cc in m}
    new = {k: v for k, v in found.items() if k not in used}
    df = pd.read_csv(data_path(), usecols=["utc_timestamp", *new.values()], parse_dates=["utc_timestamp"],
                     index_col="utc_timestamp")
    df.index = df.index.tz_localize(None)
    a, b = df.loc["2015-01-01":"2019-12-31 23:00"], df.loc["2020-01-01":"2020-09-30 23:00"]
    rows = []
    for (kind, cc), col in sorted(new.items()):
        ca, cb, mean = a[col].notna().mean(), b[col].notna().mean(), a[col].mean()
        rows.append({"kind": kind, "country": cc, "column": col, "complete_2015_19": ca, "complete_2020": cb,
                     "mean_mw": mean, "included": bool(ca >= 0.99 and cb >= 0.99 and mean >= 50)})
    return pd.DataFrame(rows)


def _init(cfg, raw, v1, sel):
    G.update(cfg=cfg, raw=raw, v1=v1, sel=sel)


def intervals(d, method, end=None, s=None):
    cfg = G["cfg"]
    if method in G["v1"]:
        return V.P.intervals(d, method, G["v1"][method], cfg, end=end, s=s)
    if s is not None:
        d = dict(d, s=s)
    return V.v2_intervals(d, method, cfg, G["sel"]["params"][method], end or len(d["y"]))


def job(j):
    cfg = G["cfg"]
    name, h, seed = j
    first = seed == cfg["seeds"][0]
    d = V.P.prepare(G["raw"], name, h, cfg, seed=seed, quantiles=True)
    prop = G["sel"]["proposed"]
    methods = list(V.P.METHODS) + [prop, "AggQT", "Betting"]
    if first:
        methods += [m for m in ABLATIONS if m != prop]
    i0, i1, n = d["i_tune"], d["i_test"], len(d["y"])
    mask = V.P.eval_mask(d, i0, i1)[:i1]
    y = d["y"][:i1]
    real = np.abs(y - pd.Series(d["y"]).shift(h).to_numpy()[:i1])
    top = mask & (real >= np.nanquantile(real[mask], 0.9))       # diagnostic only, never a method input
    rows, losses, extra = [], {}, []
    cache = {}
    for m in methods + ["QR"]:
        lo, hi = V.P.finalise(d["qlo"], d["qhi"]) if m == "QR" else intervals(d, m)
        for period, (a, b) in (("test2019", (i0, i1)), ("shift2020", (i1, n))):
            rows.append({"series": name, "kind": d["kind"], "h": h, "seed": seed, "method": m,
                         "period": period, **V.score(d, cfg, lo, hi, a, b)})
        cache[m] = (lo[:i1], hi[:i1])
    if first:
        for m in methods:
            lo, hi = cache[m]
            loss = winkler(y[i0:], lo[i0:], hi[i0:], cfg["alpha"])
            losses[m] = np.where(mask[i0:], loss, np.nan).astype(np.float32)
            cov = (y >= lo) & (y <= hi)
            extra.append({"series": name, "h": h, "method": m, "scenario": "top10_ramp", "level": 0,
                          "coverage": float(cov[top].mean()), "winkler": float("nan")})
        for factor in (1.5, 2.0):
            d2, k = V.stressed(d, "2019-07-01", factor)
            for m in CORE + [prop]:
                r = V.score(d2, cfg, *intervals(d2, m, end=i1), k, i1)
                extra.append({"series": name, "h": h, "method": m, "scenario": "error_scale_shift",
                              "level": factor, "coverage": r["coverage"], "winkler": r["winkler"]})
        s = d["s"].copy()
        drop = np.random.default_rng(1000 + h + sum(map(ord, name))).random(len(s)) < 0.5
        drop[: d["i_init"]] = False
        s[drop] = np.nan
        for m in CORE + [prop]:
            r = V.score(d, cfg, *intervals(d, m, end=i1, s=s), i0, i1)
            extra.append({"series": name, "h": h, "method": m, "scenario": "missing_feedback", "level": 0.5,
                          "coverage": r["coverage"], "winkler": r["winkler"]})
    return rows, extra, ((name, h), losses)


def analyse(res, sel, rng):
    prop = sel["proposed"]
    primary = ["FuzzCal", "AggQT", "Betting"]
    out = {"proposed": prop}
    for period in ("test2019", "shift2020"):
        t = res[res.period == period].groupby(["series", "method"]).winkler.mean().unstack()
        t = t.dropna(axis=1)                       # ablations have seed 0 only; they stay, averaged over h
        others = [m for m in t if m != prop and m not in primary]
        for family, base in (("primary", primary), ("secondary", others)):
            rows = []
            for m in base:
                use = t
                if family == "secondary" and m in ABLATIONS:      # same seed on both sides
                    use = res[(res.period == period) & (res.seed == res.seed.min())] \
                        .groupby(["series", "method"]).winkler.mean().unstack()
                d = (use[prop] - use[m]).to_numpy()
                rel = d / use[m].to_numpy() * 100
                boot = [np.median(rng.choice(rel, len(rel))) for _ in range(5000)]
                rows.append({"baseline": m, "n_series": len(d), "median_rel_percent": float(np.median(rel)),
                             "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                             "wins": int((d < 0).sum()), "p_wilcoxon": float(stats.wilcoxon(d).pvalue),
                             "rank_biserial": T.rank_biserial(d)})
            for r, p in zip(rows, T.holm([r["p_wilcoxon"] for r in rows])):
                r["p_holm"] = float(p)
            out[f"{family}_{period}"] = rows
    out["success"] = all(r["median_rel_percent"] < 0 and r["p_holm"] < 0.05 for r in out["primary_test2019"])
    return out


def timing(cfg, raw, v1, sel):
    _init(cfg, raw, v1, sel)
    name = next(f"wind_{c}" for c in cfg["series"]["wind"])
    d = V.P.prepare(raw, name, 24, cfg, seed=cfg["seeds"][0], quantiles=True)
    n = d["i_test"] - d["i_init"]
    rows = []
    for m in ["QT", "LinQT", "FuzzCal", "KernelCP", "AggQT", "Betting"] + ABLATIONS:
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            intervals(d, m, end=d["i_test"])
            ts.append(time.perf_counter() - t0)
        rows.append({"method": m, "us_per_interval": float(np.median(ts) / n * 1e6)})
    return rows


def main(workers=4):
    cfg = V.load_cfg()
    os.makedirs(OUT, exist_ok=True)
    sel = json.load(open(os.path.join(OUT, "selected_v2.json")))
    sel["params"]["TSK-avg"] = {"beta": 0.0, "share": 0.001}      # plain average of the experts (ablation)
    v1 = json.load(open(os.path.join(V.CODE, "..", "results", "selected_params.json")))["all_tasks"]
    table = select_series(cfg)
    table.to_csv(os.path.join(OUT, "confirmation_series.csv"), index=False)
    inc = table[table.included]
    cfg = dict(cfg, series={k: dict(zip(g.country, g["column"])) for k, g in inc.groupby("kind")})
    raw = load_series(cfg)
    jobs = [(f"{k}_{c}", h, s) for k, m in cfg["series"].items() for c in m for h in cfg["horizons"]
            for s in cfg["seeds"]]
    print(len(inc), "series,", len(jobs), "jobs", inc.kind.value_counts().to_dict(), flush=True)
    rows, extra, losses, done = [], [], {}, 0
    with Pool(workers, initializer=_init, initargs=(cfg, raw, v1, sel)) as pool:
        for r, e, ((name, h), loss) in pool.imap_unordered(job, jobs, chunksize=1):
            rows += r
            extra += e
            losses.update({f"{name}|{h}|{m}": v for m, v in loss.items()})
            done += 1
            if done % 20 == 0:
                print(done, "jobs done", flush=True)
    res = pd.DataFrame(rows).sort_values(["series", "h", "seed", "method", "period"])
    res.to_csv(os.path.join(OUT, "confirmation_raw.csv"), index=False)
    pd.DataFrame(extra).sort_values(["series", "h", "scenario", "level", "method"]).to_csv(
        os.path.join(OUT, "confirmation_stress.csv"), index=False)
    np.savez_compressed(os.path.join(OUT, "confirmation_losses.npz"), **losses)
    rng = np.random.default_rng(12345)
    out = analyse(res, sel, rng)
    T.PROPOSED = sel["proposed"]
    out["block_bootstrap_test2019"] = T.block_bootstrap(os.path.join(OUT, "confirmation_losses.npz"), rng)
    out["timing"] = timing(cfg, raw, v1, sel)
    json.dump(out, open(os.path.join(OUT, "confirmation_statistics.json"), "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("success", "primary_test2019", "primary_shift2020")}, indent=1))


if __name__ == "__main__":
    main()
