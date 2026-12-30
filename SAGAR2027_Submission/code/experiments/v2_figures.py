"""Figures for the v2 manuscript, from ../results/v2."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

CODE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES, FIG = os.path.join(CODE, "..", "results", "v2"), os.path.join(CODE, "..", "figures", "v2")
BLUE, GREY, INK, INK2, GRID = "#257de0", "#b4b4b4", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight",
                     "text.color": INK, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.labelcolor": INK})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"))
    plt.close(fig)


def framework():
    fig, ax = plt.subplots(figsize=(7.0, 3.1))
    ax.set_xlim(0, 112)
    ax.set_ylim(0, 48)
    ax.axis("off")

    def box(x, y, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6", fc=fc, ec=INK2, lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.8, linespacing=1.4)

    def arrow(a, b, color=INK, style="-"):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, lw=0.9, color=color,
                                     linestyle=style))

    plain, fuzzy = "#f4f4f4", "#e9f2fc"
    box(1, 31, 22, 12, "History up to t - h", plain)
    box(30, 31, 22, 12, "Base forecaster\n(any point model)", plain)
    box(1, 6, 26, 14, "Rule inputs known\nat issue time\nz1: forecast level\nz2: recent error size", fuzzy)
    box(34, 6, 22, 14, "3 x 3 fuzzy rules\nfiring strengths phi", fuzzy)
    box(63, 6, 22, 14, "8 experts per rule\nlinear consequents,\n8 step sizes", fuzzy)
    box(63, 31, 22, 12, "Per-rule expert\nweights (online)\nq_up, q_lo", fuzzy)
    box(91, 31, 20, 12, "Interval\n[f - q_lo,\nf + q_up]", plain)
    box(91, 6, 20, 14, "Observation\nupdates experts\nand weights", plain)
    arrow((24, 37), (29, 37))
    arrow((36, 30), (20, 21.5))
    arrow((28, 13), (33, 13))
    arrow((57, 13), (62, 13))
    arrow((74, 21), (74, 30))
    arrow((86, 37), (90, 37))
    arrow((101, 30), (101, 21.5))
    arrow((90, 19), (86, 19), BLUE, "--")
    arrow((92, 21.5), (84, 30), BLUE, "--")
    ax.text(86.8, 24.6, "delayed by h", fontsize=6.6, color=INK2, ha="right")
    save(fig, "fig1_framework")


def per_series(raw):
    t = raw[raw.period == "test2019"].groupby(["method", "series"]).winkler.mean()
    base = t["TSK-agg"]
    panels = [("FuzzCal", "vs. fixed-step fuzzy\ncalibrator"), ("AggQT", "vs. self-tuned single\nthreshold"),
              ("Betting", "vs. parameter-free\nbetting")]
    first = (base / t["FuzzCal"] - 1) * 100
    kinds = {"load": 0, "wind": 1, "solar": 2}
    order = sorted(base.index, key=lambda s: (kinds[s.split("_")[0]], first[s]))
    y = np.arange(len(order))
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 5.3), sharey=True, sharex=True)
    for ax, (m, title) in zip(axes, panels):
        v = ((base / t[m] - 1) * 100)[order].to_numpy()
        ax.axvline(0, color=INK2, lw=0.9)
        ax.hlines(y, 0, v, color=BLUE, lw=1.2)
        ax.plot(v, y, "o", ms=4.2, color=BLUE)
        ax.set_title(title, fontsize=8.5)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for edge in (17.5, 26.5):
            ax.axhline(edge, color=GREY, lw=0.6, ls=":")
    axes[0].set_yticks(y, [s.split("_")[0] + " " + s.split("_")[1] for s in order], fontsize=7)
    axes[0].invert_yaxis()
    axes[1].set_xlabel("Change in 2019 Winkler score, % (negative: proposed is better)")
    save(fig, "fig2_per_series")


def ingredients(raw):
    seed0 = raw[raw.seed == raw.seed.min()]
    rows = [("TSK-fixed", "Fuzzy, linear, fixed step"), ("TSK-avg", "Fuzzy, linear, plain average"),
            ("AggQT", "Self-tuned, no inputs"), ("AggFuzz", "Self-tuned, constant fuzzy rules"),
            ("AggLin", "Self-tuned linear, no rules"), ("TSK-agg-global", "Fuzzy, linear, shared weights"),
            ("TSK-agg", "Fuzzy, linear, per-rule (proposed)")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True, sharex=True)
    for ax, (period, title) in zip(axes, (("test2019", "2019"), ("shift2020", "Jan-Sep 2020"))):
        t = seed0[seed0.period == period].groupby(["method", "series"]).winkler.mean()
        v = [float(np.median((t[m] / t["FuzzCal"] - 1) * 100)) for m, _ in rows]
        y = np.arange(len(rows))
        ax.barh(y, v, height=0.62, color=[BLUE if m == "TSK-agg" else GREY for m, _ in rows])
        ax.axvline(0, color=INK2, lw=0.9)
        for yi, vi in zip(y, v):
            ax.text(vi + (0.15 if vi >= 0 else -0.15), yi, f"{vi:+.1f}", va="center",
                    ha="left" if vi >= 0 else "right", fontsize=7, color=INK)
        ax.set_title(title, fontsize=8.5)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        lo, hi = ax.get_xlim()
    axes[0].set_xlim(-5.2, 8.2)
    axes[0].set_yticks(np.arange(len(rows)), [n for _, n in rows])
    axes[0].invert_yaxis()
    fig.supxlabel("Median change in Winkler score vs. fixed-step fuzzy calibrator, % (negative is better)",
                  fontsize=8.5, y=-0.02)
    save(fig, "fig3_ingredients")


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    raw = pd.read_csv(os.path.join(RES, "confirmation_raw.csv"))
    framework()
    per_series(raw)
    ingredients(raw)
