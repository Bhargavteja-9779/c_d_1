"""Tests of PROTOCOL_v3.md, the reserve-cost analysis and the v3 figures, from ../results."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

CODE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(CODE, "..", "results")
OUT, FIG = os.path.join(RES, "v3"), os.path.join(CODE, "..", "figures", "v3")
BLUE, ORANGE, GREY, INK, INK2, GRID = "#257de0", "#d9661f", "#9a9a9a", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight",
                     "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
RATIOS = (5, 10, 20, 50)


def holm(p):
    p = np.asarray(p)
    order, adj, run = np.argsort(p), np.empty_like(p), 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def per_series(df, col="winkler", period="test"):
    return df[df.period == period].groupby(["method", "series"])[col].mean()


def compare(df, a, b, col="winkler", period="test", relative=True):
    t = per_series(df, col, period)
    x, y = t[a], t[b]
    d = (x / y - 1) * 100 if relative else x - y
    rng = np.random.default_rng(1)
    boot = [np.median(rng.choice(d.to_numpy(), len(d))) for _ in range(5000)]
    return {"a": a, "b": b, "metric": col, "period": period, "n": len(d), "median": float(np.median(d)),
            "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "wins": int((x < y).sum()), "p": float(stats.wilcoxon(x - y).pvalue)}


def reserve(df, scale_col="scale_mw"):
    """Mean over hours of width + R x exceedance, in MW, summed over series (horizons averaged)."""
    rows = []
    for r in RATIOS:
        cost = (df.width + r * (df.winkler - df.width) / 20) * df[scale_col]
        t = df.assign(cost=cost).groupby(["method", "series"]).cost.mean().groupby("method").sum()
        rows += [{"ratio": r, "method": m, "mw": float(v)} for m, v in t.items()]
    return rows


def main():
    os.makedirs(FIG, exist_ok=True)
    us = pd.read_csv(os.path.join(OUT, "us_raw.csv"))
    gef = pd.read_csv(os.path.join(OUT, "gef_raw.csv"))
    out = {}
    for t in (us, gef):                              # strata no v3 component uses (hour of day, month)
        t["gap_hm"] = (t.gap_hour + t.gap_month) / 2

    prim = [compare(us, "TSK-agg", "FuzzCal"), compare(us, "TSK-agg", "AggQT"), compare(us, "TSK-agg", "Betting"),
            compare(us, "v3", "TSK-agg"), compare(us, "v3", "TSK-agg", "gap_regime", relative=False)]
    for r, p, name in zip(prim, holm([r["p"] for r in prim]), ["R1", "R2", "R3", "N1", "N2"]):
        r.update(p_holm=float(p), id=name)
    out["primary_us"] = prim
    out["v2_replicated"] = all(r["median"] < 0 and r["p_holm"] < 0.05 for r in prim[:3])
    out["v3_more_even"] = bool(prim[4]["median"] < 0 and prim[4]["p_holm"] < 0.05 and prim[3]["median"] <= 1)
    out["v3_more_accurate"] = bool(out["v3_more_even"] and prim[3]["median"] < 0 and prim[3]["p_holm"] < 0.05)

    out["secondary_us"] = [compare(us, "v3", m, c, per, rel) for per in ("test", "later")
                           for m in ("SCP", "KernelCP", "ACI", "QT", "LinQT", "FuzzCal", "AggQT", "AggLin", "Betting",
                                     "TSK-agg", "v3-inputs-only", "v3-correction-only", "v3-linear-base")
                           for c, rel in (("winkler", True), ("gap_regime", False), ("gap_hm", False))]
    out["replication_gap_hm"] = [compare(us, "v3", m, "gap_hm", relative=False) for m in ("TSK-agg", "FuzzCal")]
    out["replication_later"] = [compare(us, "TSK-agg", m, period="later") for m in ("FuzzCal", "AggQT", "Betting")]

    day = gef[(gef.h == 24) & (gef.method == "v3")]
    t = day.groupby(["weather", "series"])[["winkler", "ramp_coverage"]].mean()
    weather = []
    for col, relative in (("winkler", True), ("ramp_coverage", False)):
        x, y = t.loc[1, col], t.loc[0, col]
        d = (x / y - 1) * 100 if relative else (x - y) * 100
        better = int((x < y).sum()) if col == "winkler" else int((x > y).sum())
        weather.append({"metric": col, "n": len(d), "median": float(np.median(d)), "better": better,
                        "p": float(stats.wilcoxon(x - y).pvalue)})
    for r, p in zip(weather, holm([r["p"] for r in weather])):
        r["p_holm"] = float(p)
    out["weather_gef"] = weather
    out["gef_v3_vs"] = [compare(gef[gef.weather == 1], "v3", m) for m in ("FuzzCal", "TSK-agg", "Betting", "QT")]
    out["gef_v3_vs_gap"] = [compare(gef[gef.weather == 1], "v3", m, "gap_regime", relative=False)
                            for m in ("FuzzCal", "TSK-agg", "Betting", "QT")]

    conf = pd.read_csv(os.path.join(RES, "v2", "confirmation_raw.csv"))
    base = pd.read_csv(os.path.join(RES, "v2", "confirmation_base.csv"))
    conf = conf[conf.seed == conf.seed.min()].merge(base[["series", "h", "scale_mw"]], on=["series", "h"])
    out["reserve_us"] = reserve(us[us.period == "test"])
    out["reserve_europe"] = reserve(conf[conf.period == "test2019"])
    json.dump(out, open(os.path.join(OUT, "statistics_v3.json"), "w"), indent=1)

    # figure: score against evenness on the US series
    labels = {"KernelCP": "Context-kernel CP", "ACI": "ACI", "QT": "Tracker", "LinQT": "Linear",
              "FuzzCal": "Fixed-step fuzzy", "AggQT": "Aggregated tracker", "AggLin": "Aggregated linear",
              "Betting": "Betting", "TSK-agg": "Self-tuning fuzzy", "v3": "Proposed"}     # split CP is off the scale
    test = us[us.period == "test"]
    ref = per_series(test, "winkler")["FuzzCal"]
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    offsets = {"ACI": (-9, 6), "QT": (6, -3), "AggQT": (-48, -12), "KernelCP": (6, -2), "LinQT": (-30, -11),
               "FuzzCal": (7, -4), "AggLin": (-44, 8), "TSK-agg": (7, -4), "v3": (7, -6), "Betting": (7, -1)}
    for m, name in labels.items():
        x = float(np.median((per_series(test, "winkler")[m] / ref - 1) * 100))
        y = float(per_series(test, "gap_regime")[m].mean() * 100)
        ax.plot(x, y, "o", ms=8 if m == "v3" else 6, color=BLUE if m == "v3" else GREY, mec="white", mew=1)
        ax.annotate(name, (x, y), xytext=offsets[m], textcoords="offset points", fontsize=7,
                    color=INK, fontweight="bold" if m == "v3" else "normal")
    ax.set_ylim(bottom=0)
    ax.margins(x=0.08)
    ax.set_xlabel("Median interval score vs. fixed-step fuzzy, % (left is better)")
    ax.set_ylabel("Coverage gap across regimes, points (down is better)")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.savefig(os.path.join(FIG, "fig_tradeoff.png"))
    plt.close(fig)

    # figure: effect of weather forecasts, per Australian site
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3), sharey=True)
    names = sorted(t.loc[0].index, key=lambda s: (s.split("_")[0], int(s.split("_")[1])))
    y = np.arange(len(names))
    for ax, col, scale, title in ((axes[0], "winkler", 1, "Day-ahead interval score (lower is better)"),
                                  (axes[1], "ramp_coverage", 100, "Coverage in large changes, % (higher is better)")):
        a, b = t.loc[0, col][names] * scale, t.loc[1, col][names] * scale
        ax.hlines(y, np.minimum(a, b), np.maximum(a, b), color=GRID, lw=2)
        ax.plot(a, y, "o", ms=5, color=ORANGE, label="without weather forecast")
        ax.plot(b, y, "o", ms=5, color=BLUE, label="with weather forecast")
        ax.set_title(title, fontsize=8.5)
        ax.tick_params(length=0)
    axes[0].set_yticks(y, [s.replace("_", " site ") for s in names], fontsize=7)
    axes[0].invert_yaxis()
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.55, -0.07))
    fig.savefig(os.path.join(FIG, "fig_weather.png"))
    plt.close(fig)

    print(json.dumps({k: out[k] for k in ("primary_us", "v2_replicated", "v3_more_even", "v3_more_accurate",
                                          "weather_gef", "replication_later")}, indent=1))


if __name__ == "__main__":
    main()
