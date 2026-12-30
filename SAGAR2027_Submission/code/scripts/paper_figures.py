"""Figures of the six-page paper, drawn at their printed size (122 mm wide): architecture and main results."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

INK, MUTED, BLUE, ORANGE, GRID = "#191919", "#666666", "#2673cc", "#d9661f", "#e3e3e3"
STYLE = {"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "text.color": INK, "axes.edgecolor": MUTED,
         "xtick.color": MUTED, "ytick.color": MUTED, "savefig.dpi": 600}
W, H = 122, 46                                                  # architecture, in millimetres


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

    def text(x, y, s, size=6.3, **kw):
        ax.text(x, y, s, fontsize=size, ha=kw.pop("ha", "center"), va=kw.pop("va", "center"), linespacing=1.25, **kw)

    def arrow(a, b, color=INK, ls="-", lw=0.8):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=6, lw=lw, color=color, linestyle=ls,
                                     shrinkA=0, shrinkB=0))

    stages = [(0.3, 23, "#f3f3f3", MUTED, "1  Forecast"), (26, 30, "#eaf2fc", BLUE, "2  Fuzzy rules"),
              (58, 26.5, "#eaf2fc", BLUE, "3  Self-tuning"), (86.3, 20.4, "#fdf0e6", ORANGE, "4  Correction"),
              (108.7, 13, "#f3f3f3", MUTED, "5  Range")]
    for x, w, fc, ec, title in stages:
        box(x, 6.5, w, 39, fc=fc, ec=ec, lw=0.7, r=1.3)
        text(x + w / 2, 42.4, title, size=6.7, fontweight="bold")

    # 1: data and base forecaster
    for y, h, s in ((28.5, 10, "load, wind, solar\nhistory to $t-h$"), (18, 8, "any forecaster\n(LightGBM)"),
                    (8, 7.5, "$\\hat{y}_t$, past errors")):
        box(1.8, y, 20, h)
        text(11.8, y + h / 2, s)
    arrow((11.8, 28.5), (11.8, 26))
    arrow((11.8, 18), (11.8, 15.5))

    # 2: membership functions and the 3 x 3 rule grid
    for y0, label in ((32.5, "forecast level $z_1$"), (22, "recent error size $z_2$")):
        x0, x1 = 29, 53
        ax.plot([x0, x1], [y0, y0], color=MUTED, lw=0.5)
        a, b, c = x0 + 3, (x0 + x1) / 2, x1 - 3
        for xs, ys in (([x0, a, b], [1, 1, 0]), ([a, b, c], [0, 1, 0]), ([b, c, x1], [0, 1, 1])):
            ax.plot(xs, y0 + 5.5 * np.array(ys), color=BLUE, lw=0.9)
        text(b, y0 - 2.1, label, size=6)
    strength = [[0.0, 0.0, 0.0], [0.1, 0.55, 0.0], [0.05, 0.3, 0.0]]        # illustrative firing pattern
    for i in range(3):
        for j in range(3):
            ax.add_patch(Rectangle((35.5 + 3.7 * j, 8 + 3.3 * i), 3.7, 3.3, fc=plt.cm.Blues(0.08 + strength[i][j]),
                                   ec="white", lw=0.8))
    text(31, 13, "9\nrules")
    text(51, 13, "$\\phi_{r,t}$", size=7)

    # 3: experts and their weights
    for k in (2, 1, 0):
        box(61 + 1.1 * k, 25.5 + 1.2 * k, 20.5, 11, ec=BLUE)
    text(71.25, 31, "8 experts per rule,\nslow to fast\nstep sizes", size=6.3)
    arrow((72.5, 25.5), (72.5, 22.5))
    box(61, 8, 23, 14.5, ec=BLUE)
    text(72.5, 19.6, "weights $w_{r,k}$")
    for k, v in enumerate((1.5, 2.4, 3.8, 6.8, 5.0, 3.0, 1.8, 1.2)):         # illustrative weights
        ax.add_patch(Rectangle((64 + 2.2 * k, 10), 1.6, v, fc=BLUE, ec="none"))

    # 4: correction layer
    box(89, 27, 15, 11, ec=ORANGE)
    text(96.5, 32.5, "clip to\n$\\pm M$")
    arrow((96.5, 27), (96.5, 23))
    box(89, 9, 15, 14, ec=ORANGE)
    text(96.5, 16, "add fuzzy\ncorrection\n$\\Sigma_r\\,\\phi_{r,t}\\, c_r$")

    # 5: interval
    text(115.2, 30, "90 %\ninterval")
    text(115.2, 18, "$\\hat{y}_t-q_t^{lo}$\nto\n$\\hat{y}_t+q_t^{up}$", size=5.8)

    for a, b in (((23.3, 25), (26, 25)), ((56, 25), (58, 25)), ((84.5, 25), (86.3, 25)), ((106.7, 25), (108.7, 25))):
        arrow(a, b, lw=1.1)

    ax.plot([115.2, 115.2], [6.5, 3], color=ORANGE, lw=0.9, ls="--")
    ax.plot([115.2, 72.5], [3, 3], color=ORANGE, lw=0.9, ls="--")
    arrow((72.5, 3), (72.5, 6.5), color=ORANGE)
    arrow((96.5, 3), (96.5, 6.5), color=ORANGE)
    text(35, 3, "delayed feedback: $y_t$ arrives $h$ hours later", size=6.3, color=ORANGE)
    fig.savefig(path)
    plt.close(fig)


def results(path, us_changes, site_names, score, large):
    """us_changes: {label: per-series % change}; score and large: (without weather, with weather) per site."""
    plt.rcParams.update(STYLE)
    fig = plt.figure(figsize=(W / 25.4, 37.5 / 25.4))
    a = fig.add_axes((0.135, 0.235, 0.30, 0.67))
    b = fig.add_axes((0.515, 0.235, 0.215, 0.67))
    c = fig.add_axes((0.765, 0.235, 0.215, 0.67))
    rng = np.random.default_rng(0)
    for i, (label, d) in enumerate(us_changes.items()):
        d = np.asarray(d)
        a.plot(d, i + rng.uniform(-0.22, 0.22, len(d)), "o", ms=2, color=BLUE, alpha=0.45, mew=0)
        a.plot([np.median(d)] * 2, [i - 0.32, i + 0.32], color=INK, lw=1.4)
    a.axvline(0, color=ORANGE, lw=0.8, ls="--")
    a.set_yticks(range(len(us_changes)), list(us_changes), fontsize=5.6)
    a.set_ylim(len(us_changes) - 0.5, -0.5)
    a.set_xlabel("score change per series (%)\nleft of 0: self-tuning is better", fontsize=5.4, labelpad=1)
    a.set_title("(a) US 2023, 92 series", fontsize=6.3, pad=2.5)
    y = np.arange(len(site_names))
    for ax, (without, with_), title, label in ((b, score, "(b) Australia: score", "day-ahead interval score"),
                                               (c, large, "(c) Large changes", "coverage (%), target 90")):
        without, with_ = np.asarray(without), np.asarray(with_)
        ax.hlines(y, np.minimum(without, with_), np.maximum(without, with_), color=GRID, lw=1.4)
        ax.plot(without, y, "o", ms=3, color=ORANGE, mew=0, label="without weather forecast")
        ax.plot(with_, y, "s", ms=3, color=BLUE, mew=0, label="with weather forecast")
        ax.set_title(title, fontsize=6.3, pad=2.5)
        ax.set_xlabel(label, fontsize=5.4, labelpad=1)
        ax.set_ylim(len(y) - 0.5, -0.5)
    c.axvline(90, color=INK, lw=0.7, ls=":")
    c.set_xlim(58, 93)
    b.set_yticks(y, site_names, fontsize=4.8)
    c.set_yticks(y, [""] * len(y))
    for ax in (a, b, c):
        ax.tick_params(length=0, labelsize=5.4, pad=1.5)
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
    handles, labels = b.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower right", ncol=2, frameon=False, fontsize=5.4, bbox_to_anchor=(1.0, -0.02),
               handletextpad=0.2, columnspacing=1.0)
    fig.savefig(path)
    plt.close(fig)


def week(path, frame, year):
    """One week of day-ahead intervals: the full method (blue) against split conformal's fixed margins (dashed)."""
    plt.rcParams.update(STYLE)
    fig = plt.figure(figsize=(W / 25.4, 33 / 25.4))
    names = (("load", "(a) Load, PJM grid"), ("solar", "(b) Solar, California"), ("wind", "(c) Wind, Texas"))
    for i, (kind, title) in enumerate(names):
        ax = fig.add_axes((0.045 + 0.327 * i, 0.2, 0.29, 0.6))
        d = frame[frame.kind == kind]
        x = np.arange(len(d)) / 24
        band = ax.fill_between(x, d.v3_lo / 1000, d.v3_hi / 1000, color=BLUE, alpha=0.3, lw=0)
        fixed, = ax.plot(x, d.SCP_lo / 1000, color=ORANGE, lw=0.6, ls=(0, (3, 1.2)))
        ax.plot(x, d.SCP_hi / 1000, color=ORANGE, lw=0.6, ls=(0, (3, 1.2)))
        obs, = ax.plot(x, d.y / 1000, color=INK, lw=0.8)
        ax.set_xlim(0, 7)
        ax.set_xticks(np.arange(7) + 0.5, ["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"])
        low = 40 if kind == "load" else 0
        ax.set_ylim(low, {"load": 120, "solar": 15, "wind": 36}[kind])
        ax.set_yticks({"load": (40, 60, 80, 100), "solar": (0, 5, 10), "wind": (0, 10, 20, 30)}[kind])
        ax.tick_params(length=0, labelsize=5.4, pad=1.2)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_title(title, fontsize=6.3, pad=2.5)
        ours, base = (round(year[kind][m]["coverage"] * 100) for m in ("v3", "SCP"))
        ax.text(0.5, 0.99, f"covered in 2023: {ours} % (fixed: {base} %)", transform=ax.transAxes, ha="center",
                va="top", fontsize=4.9, color=MUTED)
        if i == 0:
            ax.text(0, 1.04, "GW", transform=ax.transAxes, fontsize=5.2, color=MUTED, ha="right")
    fig.legend([obs, band, fixed], ["observed", "90 % interval, proposed", "90 % interval, fixed margins (split conformal)"],
               loc="lower center", ncol=3, frameon=False, fontsize=5.4, bbox_to_anchor=(0.5, -0.03),
               handletextpad=0.4, columnspacing=1.4, handlelength=1.8)
    fig.savefig(path)
    plt.close(fig)
