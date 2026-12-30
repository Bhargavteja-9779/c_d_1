"""Figures and tables, generated only from the machine-readable result files."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

MAIN = ["QR", "SCP", "RollingCP", "WeightedCP", "KernelCP", "ACI", "PID", "QT", "NormQT", "CQR-QT",
        "LinQT", "CrispQT", "FuzzCal"]
ABL = ["QT", "LinQT", "Fz-level-only", "Fz-vol-only", "CrispQT", "FuzzCal", "Fz-gaussian", "Fz-2x2", "Fz-5x5",
       "Fz-symmetric", "Fz-normalised"]
LABEL = {"QR": "Quantile regr.", "SCP": "Split CP", "RollingCP": "Rolling CP", "WeightedCP": "Weighted CP",
         "KernelCP": "Kernel CP", "ACI": "ACI", "PID": "PI control", "QT": "Tracker", "NormQT": "Normalised",
         "CQR-QT": "CQR + tracker", "LinQT": "Linear", "CrispQT": "Crisp regimes", "FuzzCal": "FuzzCal",
         "Fz-level-only": "Level only", "Fz-vol-only": "Error size only", "Fz-gaussian": "Gaussian sets",
         "Fz-2x2": "Fuzzy 2x2", "Fz-5x5": "Fuzzy 5x5", "Fz-symmetric": "Symmetric",
         "Fz-normalised": "Normalised scores"}
BLUE, ORANGE, GREY = "#1f5fa8", "#d9661f", "#9a9a9a"
plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})


def save(fig, figdir, name):
    fig.savefig(os.path.join(figdir, name + ".png"))
    plt.close(fig)


def table(df, tabdir, name):
    df.to_csv(os.path.join(tabdir, name + ".csv"), index=False)


def architecture(figdir):
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    ax.set_xlim(0, 112)
    ax.set_ylim(0, 46)
    ax.axis("off")

    def box(x, y, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6", fc=fc, ec="#333333", lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.0, linespacing=1.35)

    def arrow(a, b, color="#333333", style="-"):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, lw=0.9, color=color,
                                     linestyle=style))

    blue, orange, green = "#eef2f7", "#fdf0e6", "#e8f4ea"
    box(1, 30, 22, 11, "History up to t - h\n(load, wind or solar)", blue)
    box(30, 30, 22, 11, "Base forecaster f\n(any point model)", blue)
    box(30, 6, 22, 13, "Regime inputs\nz1: forecast level\nz2: recent error size", orange)
    box(59, 6, 23, 13, "Fuzzy rule layer\n3 x 3 triangular sets\nfiring strengths phi(z)", orange)
    box(59, 30, 23, 11, "TS rule consequents\nq_up = theta_up . phi\nq_lo = theta_lo . phi", orange)
    box(89, 30, 21, 11, "Interval\n[f - q_lo, f + q_up]", green)
    box(89, 6, 21, 13, "Observation at t\nmiss indicators\nupdate theta", green)
    arrow((24, 35.5), (29, 35.5))
    arrow((41, 29), (41, 20.5))
    arrow((53, 12.5), (58, 12.5))
    arrow((70.5, 20.5), (70.5, 29))
    arrow((83, 35.5), (88, 35.5))
    arrow((99.5, 29), (99.5, 20.5))
    arrow((88, 18), (81, 29), ORANGE, "--")
    ax.text(86.0, 24.5, "delayed by h", fontsize=6.8, color=ORANGE, ha="left")
    save(fig, figdir, "fig1_framework")


def run(out, figdir, tabdir, cfg):
    os.makedirs(figdir, exist_ok=True)
    os.makedirs(tabdir, exist_ok=True)
    res = pd.read_csv(os.path.join(out, "raw_results.csv"))
    rob = pd.read_csv(os.path.join(out, "robustness.csv"))
    eff = pd.read_csv(os.path.join(out, "efficiency.csv"))
    base = pd.read_csv(os.path.join(out, "base_forecasts.csv"))
    seed0 = cfg["seeds"][0]
    cols = ["coverage", "width", "winkler", "gap_heldout", "gap_regime", "lce168"]
    architecture(figdir)

    # ---- tables
    for period in ("test2019", "shift2020"):
        r = res[(res.period == period) & res.method.isin(MAIN)]
        t = r.groupby("method")[cols].mean().reindex(MAIN).reset_index()
        t["winkler_sd_seeds"] = (r.groupby(["method", "seed"]).winkler.mean().groupby("method").std()
                                 .reindex(MAIN).to_numpy())
        table(t, tabdir, f"table_main_{period}")
        k = r.groupby(["method", "kind"])[["coverage", "winkler", "gap_heldout"]].mean().unstack().reindex(MAIN)
        k.columns = [f"{a}_{b}" for a, b in k.columns]
        table(k.reset_index(), tabdir, f"table_bykind_{period}")
    ab = res[(res.seed == seed0) & (res.period == "test2019") & res.method.isin(ABL)]
    table(ab.groupby("method")[cols].mean().reindex(ABL).reset_index(), tabdir, "table_ablation")
    rb = rob.groupby(["scenario", "level", "method"])[["coverage", "width", "winkler", "gap_heldout",
                                                       "lce168"]].mean().reset_index()
    table(rb, tabdir, "table_robustness")
    table(eff, tabdir, "table_efficiency")
    bt = base.groupby(["kind", "h"])[["nmae", "nrmse", "persistence_nmae"]].mean().reset_index()
    table(bt, tabdir, "table_base_forecasts")
    tr = res[(res.seed == seed0) & (res.method == "FuzzCal") & (res.period == "test2019")]
    table(tr[["series", "h", "coverage", "width", "winkler", "gap_heldout"]], tabdir, "table_pertask_fuzzcal")

    # ---- figure 2: Winkler relative to split conformal, per data type
    r = res[(res.period == "test2019") & res.method.isin(MAIN)]
    w = r.groupby(["series", "h", "kind", "method"]).winkler.mean().reset_index()
    ref = w[w.method == "SCP"].set_index(["series", "h"]).winkler
    w = w.join(ref.rename("ref"), on=["series", "h"])
    w["rel"] = w.winkler / w.ref
    order = [m for m in MAIN if m != "SCP"]
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.7), sharey=True)
    for ax, kind in zip(axes, ["load", "wind", "solar"]):
        v = w[w.kind == kind].groupby("method").rel.mean().reindex(order)
        ax.barh([LABEL[m] for m in order], v - 1, left=0, color=[ORANGE if m == "FuzzCal" else BLUE for m in order])
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(kind)
        ax.set_xlabel("Winkler / split CP - 1")
    axes[0].invert_yaxis()
    save(fig, figdir, "fig2_relative_winkler")

    # ---- figure 3: coverage and conditional coverage
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    m = r.groupby("method")[["coverage", "gap_heldout", "width"]].mean().reindex(MAIN)
    ax.scatter(m.gap_heldout * 100, m.coverage * 100,
               c=[ORANGE if i == "FuzzCal" else BLUE for i in m.index], s=28)
    for name, row in m.iterrows():
        ax.annotate(LABEL[name], (row.gap_heldout * 100, row.coverage * 100), fontsize=7,
                    xytext=(3, 2), textcoords="offset points")
    ax.axhline(90, color=GREY, ls="--", lw=0.8)
    ax.set_xlabel("Held-out conditional coverage gap (percentage points)")
    ax.set_ylabel("Marginal coverage (%)")
    save(fig, figdir, "fig3_coverage")

    # ---- figure 4: example intervals and rolling coverage
    z = np.load(os.path.join(out, "example_wind_DE_h24.npz"))
    t = pd.to_datetime(z["time"].astype("datetime64[h]"))
    y = z["y"]
    fig, axes = plt.subplots(2, 1, figsize=(6.6, 4.4))
    sel = (t >= "2019-03-01") & (t < "2019-03-15")
    ax = axes[0]
    ax.fill_between(t[sel], z["lo_FuzzCal"][sel], z["hi_FuzzCal"][sel], color=ORANGE, alpha=0.3,
                    label="FuzzCal 90% interval")
    ax.plot(t[sel], z["lo_SCP"][sel], color=GREY, lw=0.8, label="Split CP bounds")
    ax.plot(t[sel], z["hi_SCP"][sel], color=GREY, lw=0.8)
    ax.plot(t[sel], y[sel], color="k", lw=0.9, label="Observed")
    ax.set_ylabel("Wind (normalised)")
    ax.legend(ncol=3, frameon=False, fontsize=7)
    ax.set_title("Germany wind, 24 h ahead, 1-14 March 2019")
    ax = axes[1]
    for name, color in [("SCP", GREY), ("ACI", "#2e8b57"), ("QT", BLUE), ("FuzzCal", ORANGE)]:
        cov = pd.Series(((y >= z[f"lo_{name}"]) & (y <= z[f"hi_{name}"])).astype(float), index=t)
        ax.plot(cov.rolling(720).mean() * 100, label=LABEL[name], color=color, lw=0.9)
    ax.axhline(90, color="k", ls="--", lw=0.7)
    ax.axvline(pd.Timestamp("2020-01-01"), color="k", lw=0.7, ls=":")
    ax.set_ylabel("30-day coverage (%)")
    ax.legend(ncol=4, frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, figdir, "fig4_example")

    # ---- figure 5: ablation
    a = ab.groupby("method")[["winkler", "gap_heldout"]].mean().reindex(ABL)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    for ax, c, lab, k in [(axes[0], "winkler", "Winkler score (lower is better)", 1),
                          (axes[1], "gap_heldout", "Held-out coverage gap (pp)", 100)]:
        ax.barh([LABEL[m] for m in ABL], a[c] * k, color=[ORANGE if i == "FuzzCal" else BLUE for i in ABL])
        ax.set_xlabel(lab)
    axes[0].invert_yaxis()
    save(fig, figdir, "fig5_ablation")

    # ---- figure 6: robustness
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.4))
    for ax, sc, lab in [(axes[0], "missing_feedback", "Fraction of feedback lost"),
                        (axes[1], "context_noise", "Noise s.d. on regime inputs"),
                        (axes[2], "error_scale_shift", "Error-scale factor after shift")]:
        g = rb[rb.scenario == sc]
        for name, color in [("SCP", GREY), ("KernelCP", "#7b4fa3"), ("ACI", "#2e8b57"), ("QT", BLUE),
                            ("LinQT", "#b59a00"), ("FuzzCal", ORANGE)]:
            v = g[g.method == name]
            if len(v):
                ax.plot(v.level.astype(float), v.coverage * 100, marker="o", ms=3, label=LABEL[name], color=color)
        ax.axhline(90, color="k", ls="--", lw=0.6)
        ax.set_xlabel(lab, fontsize=7.5)
    axes[0].set_ylabel("Coverage (%)")
    axes[2].legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    save(fig, figdir, "fig6_robustness")

    # ---- figure 7: rule consequents
    rules = json.load(open(os.path.join(out, "rules_wind_DE_h24.json")))
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.4))
    for ax, side, title in [(axes[0], "upper", "Upper offset q+"), (axes[1], "lower", "Lower offset q-")]:
        mat = np.array(rules[side]).reshape(3, 3)
        ax.imshow(mat, cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=7,
                        color="white" if mat[i, j] > (mat.min() + mat.max()) / 2 else "black")
        ax.set_xticks(range(3), ["small", "medium", "large"])
        ax.set_yticks(range(3), ["low", "medium", "high"])
        ax.set_xlabel("recent error")
        ax.set_title(title)
    axes[0].set_ylabel("forecast level")
    fig.tight_layout()
    save(fig, figdir, "fig7_rules")
