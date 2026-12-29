"""Paired tests across series and a moving-block bootstrap across time."""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

PROPOSED = "FuzzCal"


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def rank_biserial(d):
    d = d[d != 0]
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def series_table(res, metric, period):
    """Series x method matrix: metric averaged over seeds and horizons (one value per series)."""
    r = res[(res.period == period)]
    return r.groupby(["series", "method"])[metric].mean().unstack()


def paired(res, metric, period, relative, rng):
    t = series_table(res, metric, period)
    out = []
    for m in t.columns:
        if m == PROPOSED:
            continue
        d = (t[PROPOSED] - t[m]).to_numpy()
        eff = d / t[m].to_numpy() * 100 if relative else d
        boot = [np.median(rng.choice(eff, len(eff))) for _ in range(5000)]
        out.append({"metric": metric, "period": period, "baseline": m, "n_series": len(d),
                    "median_diff": float(np.median(eff)),
                    "unit": "percent of baseline" if relative else "absolute",
                    "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                    "wins": int((d < 0).sum()), "p_wilcoxon": float(stats.wilcoxon(d).pvalue),
                    "rank_biserial": rank_biserial(d)})
    for o, p in zip(out, holm([o["p_wilcoxon"] for o in out])):
        o["p_holm"] = float(p)
    return out


def block_bootstrap(losses_path, rng, block=168, reps=5000):
    """CI for the mean hourly loss difference (FuzzCal - baseline), averaged over all tasks."""
    z = np.load(losses_path)
    keys = {}
    for k in z.files:
        series, h, m = k.split("|")
        keys.setdefault(m, {})[(series, h)] = z[k]
    tasks = sorted(keys[PROPOSED])
    prop = np.vstack([keys[PROPOSED][t] for t in tasks])
    out = []
    for m in keys:
        if m == PROPOSED:
            continue
        diff = prop - np.vstack([keys[m][t] for t in tasks])
        hourly = np.nanmean(diff, axis=0)
        hourly = hourly[~np.isnan(hourly)]
        n = len(hourly)
        k = int(np.ceil(n / block))
        cs = np.concatenate([[0], np.cumsum(hourly)])
        block_sums = cs[block:] - cs[:-block]
        means = [block_sums[rng.integers(0, len(block_sums), k)].sum() / (k * block) for _ in range(reps)]
        base_mean = np.nanmean(np.vstack([keys[m][t] for t in tasks]))
        out.append({"baseline": m, "mean_diff": float(hourly.mean()),
                    "relative_percent": float(100 * np.nanmean(diff) / base_mean),
                    "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
                    "block_hours": block, "replicates": reps})
    return out


def run(out, cfg):
    rng = np.random.default_rng(12345)
    res = pd.read_csv(os.path.join(out, "raw_results.csv"))
    result = {"paired_across_series": [], "friedman": {}}
    for period in ("test2019", "shift2020"):
        for metric, rel in (("winkler", True), ("gap_heldout", False), ("lce168", False), ("width", True)):
            result["paired_across_series"] += paired(res, metric, period, rel, rng)
        t = series_table(res, "winkler", period)
        result["friedman"][period] = {"p": float(stats.friedmanchisquare(*[t[c] for c in t]).pvalue),
                                      "mean_rank": t.rank(axis=1).mean().round(3).to_dict()}
    result["block_bootstrap_test2019"] = block_bootstrap(os.path.join(out, "test_losses.npz"), rng)
    json.dump(result, open(os.path.join(out, "statistics.json"), "w"), indent=1)

    summary = (res.groupby(["period", "kind", "method"])
               .mean(numeric_only=True).drop(columns=["seed", "h"]))
    seed_sd = (res[res.method.isin(res[res.seed == res.seed.max()].method.unique())]
               .groupby(["period", "method", "seed"]).winkler.mean().groupby(["period", "method"]).std())
    metrics = {"by_kind": {"|".join(k): v for k, v in summary.round(6).to_dict("index").items()},
               "winkler_sd_over_seeds": {"|".join(k): v for k, v in seed_sd.fillna(0).to_dict().items()}}
    json.dump(metrics, open(os.path.join(out, "metrics.json"), "w"), indent=1)
