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


MAIN_BASELINES = ["QR", "SCP", "RollingCP", "WeightedCP", "KernelCP", "ACI", "PID", "QT", "NormQT", "CQR-QT",
                  "LinQT", "CrispQT"]


def paired(res, metric, period, relative, rng, baselines, family):
    """Holm correction is applied within one family (main baselines, or ablation variants)."""
    t = series_table(res, metric, period)
    out = []
    for m in baselines:
        d = (t[PROPOSED] - t[m]).to_numpy()
        eff = d / t[m].to_numpy() * 100 if relative else d
        boot = [np.median(rng.choice(eff, len(eff))) for _ in range(5000)]
        out.append({"family": family, "metric": metric, "period": period, "baseline": m, "n_series": len(d),
                    "median_diff": float(np.median(eff)),
                    "unit": "percent of baseline" if relative else "absolute",
                    "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                    "wins": int((d < 0).sum()), "p_wilcoxon": float(stats.wilcoxon(d).pvalue),
                    "rank_biserial": rank_biserial(d)})
    for o, p in zip(out, holm([o["p_wilcoxon"] for o in out])):
        o["p_holm"] = float(p)
    return out


def block_bootstrap(losses_path, rng, block=168, reps=5000):
    """CI for the task-averaged Winkler difference (FuzzCal - baseline), resampling 168-hour time blocks.

    Every task has equal weight, as in the result tables; the same blocks are used for all tasks so that
    cross-series dependence is preserved. Uses the first seed."""
    z = np.load(losses_path)
    keys = {}
    for k in z.files:
        series, h, m = k.split("|")
        keys.setdefault(m, {})[(series, h)] = z[k]
    tasks = sorted(keys[PROPOSED])
    prop = np.vstack([keys[PROPOSED][t] for t in tasks]).astype(float)
    n = prop.shape[1]
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, (reps, nb))
    out = []
    for m in keys:
        if m == PROPOSED:
            continue
        other = np.vstack([keys[m][t] for t in tasks]).astype(float)
        diff = prop - other
        ok = ~np.isnan(diff)
        cs = np.hstack([np.zeros((len(tasks), 1)), np.cumsum(np.where(ok, diff, 0), axis=1)])
        cn = np.hstack([np.zeros((len(tasks), 1)), np.cumsum(ok, axis=1)])
        bs, bn = cs[:, block:] - cs[:, :-block], cn[:, block:] - cn[:, :-block]
        means = np.array([(bs[:, s].sum(axis=1) / bn[:, s].sum(axis=1)).mean() for s in starts])
        point = float(np.nanmean(diff, axis=1).mean())
        out.append({"baseline": m, "mean_diff": point,
                    "relative_percent": float(100 * point / np.nanmean(other, axis=1).mean()),
                    "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
                    "block_hours": block, "replicates": reps})
    return out


def run(out, cfg):
    rng = np.random.default_rng(12345)
    res = pd.read_csv(os.path.join(out, "raw_results.csv"))
    result = {"paired_across_series": [], "friedman": {}}
    seed0 = res[res.seed == cfg["seeds"][0]]
    ablations = sorted(set(seed0.method) - set(MAIN_BASELINES) - {PROPOSED})
    for period in ("test2019", "shift2020"):
        for metric, rel in (("winkler", True), ("gap_heldout", False), ("lce168", False), ("width", True)):
            result["paired_across_series"] += paired(res, metric, period, rel, rng, MAIN_BASELINES, "main")
            result["paired_across_series"] += paired(seed0, metric, period, rel, rng, ablations, "ablation")
        t = series_table(res[res.method.isin(MAIN_BASELINES + [PROPOSED])], "winkler", period)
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
