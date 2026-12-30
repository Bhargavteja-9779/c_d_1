"""Figures of the six-page paper, drawn at their printed size (122 mm wide): architecture and main results."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

INK, MUTED, BLUE, ORANGE, GRID = "#191919", "#666666", "#2673cc", "#d9661f", "#e3e3e3"
STYLE = {"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "text.color": INK, "axes.edgecolor": MUTED,
         "xtick.color": MUTED, "ytick.color": MUTED, "savefig.dpi": 600}
W, H = 122, 60                                                  # architecture, in millimetres


def architecture(path):
    plt.rcParams.update(STYLE)
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    def box(x, y, w, h, fc="white", ec=MUTED, lw=0.6, r=1.0):
        ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r}", fc=fc, ec=ec,
                                    lw=lw))

    def text(x, y, s, size=5.8, **kw):
        ax.text(x, y, s, fontsize=size, ha=kw.pop("ha", "center"), va=kw.pop("va", "center"), linespacing=1.3, **kw)

    def arrow(a, b, color=INK, ls="-", lw=0.8):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=6, lw=lw, color=color, linestyle=ls,
                                     shrinkA=0, shrinkB=0))

    # stage panels
    stages = [(0.3, 22, "#f3f3f3", MUTED, "1  Forecast"), (25, 30.5, "#eaf2fc", BLUE, "2  Fuzzy rules"),
              (58, 27, "#eaf2fc", BLUE, "3  Self-tuning"), (88, 17, "#fdf0e6", ORANGE, "4  Correction"),
              (107.5, 14.2, "#f3f3f3", MUTED, "5  Interval")]
    for x, w, fc, ec, title in stages:
        box(x, 9, w, 50.5, fc=fc, ec=ec, lw=0.7, r=1.3)
        text(x + w / 2, 56.4, title, size=6.4, fontweight="bold")

    # 1: data and base forecaster
    for y, s in ((43.5, "Load, wind, solar\nhistory up to $t-h$\ncalendar, weather"),
                 (27.5, "Base forecaster\n(LightGBM or\nany model)"),
                 (12, "Forecast $\\hat{y}_t$ and\npast errors $s_i$")):
        box(2, y, 18.6, 10.5 if y > 12 else 9)
        text(11.3, y + (5.25 if y > 12 else 4.5), s, size=5.3)
    arrow((11.3, 43.5), (11.3, 38))
    arrow((11.3, 27.5), (11.3, 21))

    # 2: membership functions and the 3 x 3 rule grid
    for y0, label in ((44.5, "forecast level $z_1$"), (33, "recent error size $z_2$")):
        x0, x1 = 28, 52.5
        ax.plot([x0, x1], [y0, y0], color=MUTED, lw=0.5)
        a, b, c = x0 + 3, (x0 + x1) / 2, x1 - 3
        for xs, ys in (([x0, a, b], [1, 1, 0]), ([a, b, c], [0, 1, 0]), ([b, c, x1], [0, 1, 1])):
            ax.plot(xs, y0 + 5 * np.array(ys), color=BLUE, lw=0.9)
        for x, s in ((a, "low"), (b, "mid"), (c, "high")):
            text(x, y0 + 6.5, s, size=4.8, color=MUTED)
        text((x0 + x1) / 2, y0 - 2, label, size=5.3)
    strength = [[0.0, 0.0, 0.0], [0.1, 0.55, 0.0], [0.05, 0.3, 0.0]]        # illustrative firing pattern
    for i in range(3):
        for j in range(3):
            v = strength[i][j]
            ax.add_patch(Rectangle((33.5 + 4.6 * j, 13.2 + 4.3 * i), 4.6, 4.3, fc=plt.cm.Blues(0.08 + v), ec="white",
                                   lw=0.8))
    text(30.2, 19.6, "9\nrules", size=5.6)
    text(50.8, 19.6, "firing\n$\\phi_{r,t}$", size=5.6)

    # 3: experts and their weights
    for k in (2, 1, 0):
        box(60.5 + 1.1 * k, 38 + 1.4 * k, 19.5, 12, ec=BLUE)
    text(70.25, 44, "8 experts per rule\nlinear outputs\n$\\theta_r^{(k)\\top} x_t$\nsteps 0.002–0.4 $\\sigma_0$",
         size=5.2)
    arrow((71.5, 37.5), (71.5, 32.5))
    box(60.5, 12, 22, 20, ec=BLUE)
    text(71.5, 29, "weights $w_{r,k}$", size=5.6)
    for k, v in enumerate((2.0, 3.2, 5.0, 8.6, 6.4, 4.0, 2.4, 1.6)):         # illustrative weights
        ax.add_patch(Rectangle((63 + 2.2 * k, 17.5), 1.6, v, fc=BLUE, ec="none"))
    text(71.5, 14.8, "exponential + fixed share", size=4.4, color=MUTED)

    # 4: correction layer
    box(89.5, 33, 14, 15, ec=ORANGE)
    text(96.5, 40.5, "clip to\n$\\pm M$", size=5.8)
    arrow((96.5, 33), (96.5, 29))
    box(89.5, 13, 14, 16, ec=ORANGE)
    text(96.5, 24.3, "add fuzzy\nterm", size=5.6)
    text(96.5, 17, "$\\sum_r \\phi_{r,t}\\, c_r$", size=5.8)

    # 5: interval sketch (illustrative shape)
    x = np.linspace(109.3, 120, 60)
    mid = 32 + 5 * np.sin((x - 109) / 2.2) + 1.5 * np.sin((x - 109) / 0.9)
    half = 3.5 + 2.5 * np.abs(np.sin((x - 109) / 3.4))
    ax.fill_between(x, mid - half, mid + half, color=BLUE, alpha=0.25, lw=0)
    ax.plot(x, mid, color=BLUE, lw=0.8)
    ax.plot(x[::6], (mid + 2.2 * np.sin(np.arange(60) * 1.7))[::6], "o", ms=1.6, color=INK)
    text(114.6, 48, "90 %\nprediction\ninterval", size=5.6)
    text(114.6, 16.5, "$[\\hat{y}_t-q^{lo}_t,$\n$\\ \\hat{y}_t+q^{up}_t]$", size=5.3)

    # flow between stages
    for a, b in (((22.3, 34), (25, 34)), ((55.5, 34), (58, 34)), ((85, 34), (88, 34)), ((105, 34), (107.5, 34))):
        arrow(a, b, lw=1.1)

    # delayed feedback
    ax.plot([114.6, 114.6], [9, 4.5], color=ORANGE, lw=0.9, ls="--")
    ax.plot([114.6, 71.5], [4.5, 4.5], color=ORANGE, lw=0.9, ls="--")
    arrow((71.5, 4.5), (71.5, 9), color=ORANGE)
    arrow((96.5, 4.5), (96.5, 9), color=ORANGE)
    text(36, 4.5, "Delayed feedback: outcome $y_t$ arrives $h$ hours later", size=5.8, color=ORANGE)
    fig.savefig(path)
    plt.close(fig)


def results(path, us_changes, site_names, score, large):
    """us_changes: {label: per-series % change}; score and large: (without weather, with weather) per site."""
    plt.rcParams.update(STYLE)
    fig = plt.figure(figsize=(W / 25.4, 43 / 25.4))
    a = fig.add_axes((0.135, 0.19, 0.30, 0.71))
    b = fig.add_axes((0.515, 0.19, 0.215, 0.71))
    c = fig.add_axes((0.765, 0.19, 0.215, 0.71))
    rng = np.random.default_rng(0)
    for i, (label, d) in enumerate(us_changes.items()):
        d = np.asarray(d)
        a.plot(d, i + rng.uniform(-0.22, 0.22, len(d)), "o", ms=2, color=BLUE, alpha=0.45, mew=0)
        a.plot([np.median(d)] * 2, [i - 0.32, i + 0.32], color=INK, lw=1.4)
    a.axvline(0, color=ORANGE, lw=0.8, ls="--")
    a.set_yticks(range(len(us_changes)), list(us_changes), fontsize=5.6)
    a.set_ylim(len(us_changes) - 0.5, -0.5)
    a.set_xlabel("score change per series (%)\nleft of 0: self-tuning is better", fontsize=5.4, labelpad=1)
    a.set_title("(a) US 2023, 92 series", fontsize=6.3)
    y = np.arange(len(site_names))
    for ax, (without, with_), title, label in ((b, score, "(b) Australia: score", "day-ahead interval score"),
                                               (c, large, "(c) Large changes", "coverage (%)")):
        without, with_ = np.asarray(without), np.asarray(with_)
        ax.hlines(y, np.minimum(without, with_), np.maximum(without, with_), color=GRID, lw=1.4)
        ax.plot(without, y, "o", ms=3, color=ORANGE, mew=0, label="without weather forecast")
        ax.plot(with_, y, "s", ms=3, color=BLUE, mew=0, label="with weather forecast")
        ax.set_title(title, fontsize=6.3)
        ax.set_xlabel(label, fontsize=5.4, labelpad=1)
        ax.set_ylim(len(y) - 0.5, -0.5)
    b.set_yticks(y, site_names, fontsize=4.8)
    c.set_yticks(y, [""] * len(y))
    for ax in (a, b, c):
        ax.tick_params(length=0, labelsize=5.4, pad=1.5)
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
    handles, labels = b.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower right", ncol=2, frameon=False, fontsize=5.4, bbox_to_anchor=(1.0, -0.035),
               handletextpad=0.2, columnspacing=1.0)
    fig.savefig(path)
    plt.close(fig)
