"""Figures of the six-page paper, drawn at their printed size (122 mm wide): architecture and main results."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

INK, MUTED, BLUE, ORANGE, GRID = "#191919", "#666666", "#2673cc", "#d9661f", "#e3e3e3"
STYLE = {"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "text.color": INK, "axes.edgecolor": MUTED,
         "xtick.color": MUTED, "ytick.color": MUTED, "savefig.dpi": 600}
W, H = 122, 66                                                  # architecture, in millimetres


def architecture(path, state, frame):
    """Six-stage pipeline. Every plot and number inside it is real: the US load series of the example week, with the
    method's recorded state at one hour (results/v3/example_state.json)."""
    plt.rcParams.update(STYLE)
    fig = plt.figure(figsize=(W / 25.4, 0.875 * H / 25.4))      # drawn on a 66-unit grid, printed 58 mm high
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    week_ = frame[frame.kind == "load"].reset_index(drop=True)
    hours = np.arange(len(week_)) / 24
    now = int(np.flatnonzero(week_.time.astype(str) == state["hour_utc"])[0])
    phi = np.array(state["phi"]).reshape(3, 3)

    def box(x, y, w, h, fc="white", ec=MUTED, lw=0.6, r=1.0, z=1):
        ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r}", fc=fc, ec=ec,
                                    lw=lw, zorder=z))

    def text(x, y, s, size=5.8, **kw):
        ax.text(x, y, s, fontsize=size, ha=kw.pop("ha", "center"), va=kw.pop("va", "center"), linespacing=1.2, **kw)

    def arrow(points, color=INK, ls="-", lw=0.9, head=True):
        xs, ys = zip(*points)
        ax.plot(xs[:-1] + (xs[-1],), ys, color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=3)
        if head:
            ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=7, lw=0,
                                         color=color, shrinkA=0, shrinkB=0, zorder=4))

    def inset(x, y, w, h):
        a = fig.add_axes((x / W, y / H, w / W, h / H), zorder=5)
        a.set_facecolor("none")
        a.tick_params(length=0, labelsize=5.2, pad=0.6)
        for side in ("top", "right", "left"):
            a.spines[side].set_visible(False)
        a.spines["bottom"].set_linewidth(0.5)
        return a

    X, WD = (0.3, 40.3, 85.2), (36.5, 41.4, 36.5)
    TOP, HT, BOT, HB = 33.2, 32.5, 4.6, 24.4
    panels = [(0, TOP, HT, "#f4f4f4", MUTED, "1  Grid data and forecast"),
              (1, TOP, HT, "#eaf2fc", BLUE, "2  Fuzzy operating regimes"),
              (2, TOP, HT, "#eaf2fc", BLUE, "3  Expert bank in every rule"),
              (0, BOT, HB, "#eaf2fc", BLUE, "4  Self-tuning mix"),
              (1, BOT, HB, "#fdf0e6", ORANGE, "5  Fuzzy correction layer"),
              (2, BOT, HB, "#f4f4f4", MUTED, "6  90 % prediction interval")]
    for i, y, h, fc, ec, title in panels:
        box(X[i], y, WD[i], h, fc=fc, ec=ec, lw=0.7, r=1.4)
        text(X[i] + WD[i] / 2, y + h - 2.3, title, size=6.2, fontweight="bold")

    # ---- 1: pictograms (power-line tower, wind turbine, solar panel) and the real forecast
    def pylon(x, y):
        for a, b in (((-2.4, 0), (-0.5, 7)), ((2.4, 0), (0.5, 7)), ((-1.9, 1.8), (1.45, 3.6)),
                     ((1.9, 1.8), (-1.45, 3.6)), ((-1.45, 3.6), (0.95, 5.3)), ((1.45, 3.6), (-0.95, 5.3)),
                     ((-2.6, 5.3), (2.6, 5.3)), ((-1.9, 6.9), (1.9, 6.9))):
            ax.plot([x + a[0], x + b[0]], [y + a[1], y + b[1]], color=INK, lw=0.55)

    def turbine(x, y):
        ax.add_patch(Polygon([(x - 0.55, y), (x + 0.55, y), (x + 0.18, y + 5), (x - 0.18, y + 5)], fc=INK, lw=0))
        for angle in (90, 210, 330):
            t = np.radians(angle)
            d, n = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
            hub = np.array([x, y + 5])
            ax.add_patch(Polygon([hub, hub + 1.1 * d + 0.42 * n, hub + 3.1 * d, hub + 1.1 * d - 0.1 * n], fc=BLUE,
                                 lw=0))
        ax.add_patch(Circle((x, y + 5), 0.42, fc=INK, lw=0, zorder=2))

    def solar(x, y):
        ax.add_patch(Circle((x + 2.3, y + 6.3), 1.05, fc="#f2a81d", lw=0))
        for t in np.linspace(0, 2 * np.pi, 9)[:-1]:
            ax.plot(x + 2.3 + np.array([1.45, 2.05]) * np.cos(t), y + 6.3 + np.array([1.45, 2.05]) * np.sin(t),
                    color="#f2a81d", lw=0.6)
        corners = np.array([(-3.4, 1.2), (1.6, 1.2), (3.0, 4.4), (-2.0, 4.4)]) + (x, y)
        ax.add_patch(Polygon(corners, fc="#1f4e86", ec=INK, lw=0.4))
        for f in (0.25, 0.5, 0.75):
            ax.plot(*zip(corners[0] + f * (corners[1] - corners[0]), corners[3] + f * (corners[2] - corners[3])),
                    color="white", lw=0.35)
        ax.plot(*zip((corners[0] + corners[3]) / 2, (corners[1] + corners[2]) / 2), color="white", lw=0.35)
        ax.plot([x - 0.6, x - 0.6], [y, y + 1.2], color=INK, lw=0.7)

    for draw, dx, label in ((pylon, 6.8, "load"), (turbine, 18.3, "wind"), (solar, 29.4, "solar")):
        draw(X[0] + dx, 53.1)
        text(X[0] + dx, 51.6, label, color=MUTED)
    a = inset(X[0] + 4.3, 41.8, 30.5, 7.8)
    a.plot(hours, week_.y / 1000, color=INK, lw=0.7)
    a.plot(hours, week_.pred / 1000, color=BLUE, lw=0.7, ls=(0, (2.5, 1)))
    a.axvline(hours[now], color=ORANGE, lw=0.6)
    a.set_xlim(0, 7)
    a.set_xticks([0.5, 2.5, 4.5, 6.5], ["Mon", "Wed", "Fri", "Sun"])
    a.set_yticks([70, 90])
    text(X[0] + WD[0] / 2, 35.6, "PJM load (GW): observed —\nforecast $\\hat{y}_t$ - - - (LightGBM)", size=5.5)

    # ---- 2: real membership functions and the real rule firing strengths
    def members(y0, centres, value, degree, label):
        a = inset(X[1] + 3.0, y0, 20.5, 6.6)
        lo, mid, hi = centres
        pad = 0.22 * (hi - lo)
        for xs, ys, c in (([lo - pad, lo, mid], [1, 1, 0], "#8fbdee"), ([lo, mid, hi], [0, 1, 0], BLUE),
                          ([mid, hi, hi + pad], [0, 1, 1], "#12447f")):
            a.plot(xs, ys, color=c, lw=0.9)
        a.axvline(value, color=ORANGE, lw=0.7)
        for d_ in degree:
            if d_ > 0:
                a.plot(value, d_, "o", ms=2.4, color=ORANGE, mew=0)
        a.set_xlim(lo - pad, hi + pad)
        a.set_ylim(0, 1.12)
        a.set_yticks([])
        a.set_xticks([lo, mid, hi], [f"{v:.0f}" if v > 20 else f"{v:.1f}" for v in centres])
        text(X[1] + 12.7, y0 + 8.0, label, size=5.5)

    members(51.6, state["centres_level"], state["level"], state["member_level"],
            f"forecast level $z_1$ = {state['level']:.1f} GW")
    members(39.4, state["centres_error"], state["error"], state["member_error"],
            f"recent error $z_2$ = {state['error']:.1f} GW")
    x0, y0, cell = X[1] + 27.6, 42.6, 3.9
    for i in range(3):                                   # rows: forecast level; columns: recent error
        for j in range(3):
            ax.add_patch(Rectangle((x0 + cell * j, y0 + cell * i), cell, cell, fc=plt.cm.Blues(0.06 + 1.5 * phi[i, j]),
                                   ec="white", lw=0.9, zorder=2))
            if phi[i, j] > 0:
                text(x0 + cell * (j + 0.5), y0 + cell * (i + 0.5), f".{round(phi[i, j] * 100):02d}", size=5.4,
                     color="white" if phi[i, j] > 0.25 else INK, zorder=3)
    for k, s in enumerate(("L", "M", "H")):
        text(x0 - 1.3, y0 + cell * (k + 0.5), s, size=5.3, color=MUTED)
        text(x0 + cell * (k + 0.5), y0 - 1.5, s, size=5.3, color=MUTED)
    text(x0 + 1.5 * cell, y0 + 3 * cell + 1.7, "9 rules: $\\phi_{r,t}$", size=5.6)
    text(x0 + 1.5 * cell, y0 - 3.9, "rows $z_1$, cols $z_2$", size=5.3, color=MUTED)
    text(X[1] + WD[1] / 2, 35.4, "sets at the 10th, 50th and 90th percentiles", size=5.4, color=MUTED)

    # ---- 3: the eight experts' real margins over the week
    a = inset(X[2] + 4.0, 46.4, 30.6, 13.2)
    shades = [plt.cm.Blues(v) for v in np.linspace(0.32, 1.0, 8)]
    shown = ((0, "#8fbdee", "slow"), (4, BLUE, "medium"), (7, "#0b2f5c", "fast"))
    for k, colour, _ in shown:
        a.plot(hours, state["expert_margin_week"][k], color=colour, lw=0.75)
    a.axvline(hours[now], color=ORANGE, lw=0.6)
    a.set_xlim(0, 7)
    a.set_xticks([0.5, 2.5, 4.5, 6.5], ["Mon", "Wed", "Fri", "Sun"])
    a.locator_params(axis="y", nbins=3)
    for n, (_, colour, name) in enumerate(shown):
        x = X[2] + (3.0, 12.6, 26.2)[n]
        ax.plot([x, x + 2.2], [42.7, 42.7], color=colour, lw=1.6)
        text(x + 2.7, 42.7, name, ha="left", size=5.4)
    text(X[2] + WD[2] / 2, 37.6, "8 step sizes, 0.002–0.4 $\\sigma_0$ (3 shown)\nupper margins (GW); inputs also\n"
                                 "take last 3-h change and ramp", size=5.3)

    # ---- 4: the real mixing weights at the marked hour
    a = inset(X[0] + 3.4, 12.2, 30.8, 10.4)
    a.bar(np.arange(8), state["mixed_weights"], color=shades, width=0.78)
    a.set_xticks(range(8), [".002", "", ".01", "", ".05", "", ".2", ""])
    a.tick_params(labelsize=5.0)
    a.set_yticks([])
    a.set_ylim(0, 1.3 * max(state["mixed_weights"]))
    a.text(0.99, 0.96, "weights $w_{r,k}$\nmixed by $\\phi_{r,t}$", transform=a.transAxes, ha="right", va="top",
           fontsize=5.4, color=MUTED)
    text(X[0] + WD[0] / 2, 7.6, f"exponential weights + uniform mix\n→ base margin $\\tilde{{q}}_t$ = "
                                f"{state['base_margin']:.2f} GW", size=5.6)

    # ---- 5: the real rule-wise corrections
    c = np.array(state["rule_corrections"]).reshape(3, 3)
    x0, y0, cw, ch = X[1] + 4.4, 9.6, 5.0, 3.7
    cmap, top = plt.cm.RdBu_r, np.abs(c).max() * 1.5
    for i in range(3):
        for j in range(3):
            ax.add_patch(Rectangle((x0 + cw * j, y0 + ch * i), cw, ch, fc=cmap(0.5 + 0.5 * c[i, j] / top), ec="white",
                                   lw=0.9, zorder=2))
            text(x0 + cw * (j + 0.5), y0 + ch * (i + 0.5), f"{c[i, j]:+.1f}".replace("-", "−"), size=5.4, zorder=3)
    text(x0 + 1.5 * cw, y0 - 1.6, "corrections $c_r$ (GW)", size=5.4, color=MUTED)
    text(X[1] + 30.6, 21.0, "clip $\\tilde{q}_t$ to $\\pm M$,\nthen add", size=5.7)
    text(X[1] + 30.6, 15.6, "$\\Sigma_r\\, \\phi_{r,t} c_r$\n" + f"= {state['correction']:.2f} GW".replace("-", "−"), size=5.6)
    text(X[1] + 30.6, 9.0, f"$q_t$ = {state['margin_up']:.2f} GW", size=6.0, fontweight="bold")

    # ---- 6: the real interval over the week
    a = inset(X[2] + 4.0, 13.3, 30.6, 10.0)
    a.fill_between(hours, week_.v3_lo / 1000, week_.v3_hi / 1000, color=BLUE, alpha=0.3, lw=0)
    a.plot(hours, week_.y / 1000, color=INK, lw=0.7)
    lo, hi = state["interval"]
    a.plot([hours[now]] * 2, [lo, hi], color=ORANGE, lw=1.1)
    a.set_xlim(0, 7)
    a.set_xticks([0.5, 2.5, 4.5, 6.5], ["Mon", "Wed", "Fri", "Sun"])
    a.set_yticks([70, 90])
    text(X[2] + WD[2] / 2, 7.4, f"orange hour: {lo:.1f}–{hi:.1f} GW\nobserved {state['observed']:.1f} GW: covered",
         size=5.6)

    # ---- flow and delayed feedback
    mid_top, mid_bot = TOP + HT / 2, BOT + HB / 2
    for i in (0, 1):
        arrow([(X[i] + WD[i] + 0.1, mid_top), (X[i + 1] - 0.1, mid_top)])
        arrow([(X[i] + WD[i] + 0.1, mid_bot), (X[i + 1] - 0.1, mid_bot)])
    gap = (TOP + BOT + HB) / 2
    arrow([(X[2] + 8, TOP), (X[2] + 8, gap), (X[0] + 28, gap), (X[0] + 28, BOT + HB)])
    low = 2.6
    arrow([(X[2] + 18, BOT), (X[2] + 18, low), (X[0] + 18, low)], color=ORANGE, ls="--", head=False)
    for i in (0, 1):
        arrow([(X[i] + 18, low), (X[i] + 18, BOT)], color=ORANGE, ls="--")
    text(X[1] + 20.7, 1.0, "delayed feedback: $y_t$ arrives $h$ hours later and updates stages 3–5",
         size=5.6, color=ORANGE)
    fig.savefig(path)
    plt.close(fig)


def results(path, us_changes, site_names, score, large):
    """us_changes: {label: per-series % change}; score and large: (without weather, with weather) per site."""
    plt.rcParams.update(STYLE)
    fig = plt.figure(figsize=(W / 25.4, 35 / 25.4))
    a = fig.add_axes((0.14, 0.345, 0.30, 0.57))
    b = fig.add_axes((0.515, 0.345, 0.215, 0.57))
    c = fig.add_axes((0.765, 0.345, 0.215, 0.57))
    rng = np.random.default_rng(0)
    for i, (label, d) in enumerate(us_changes.items()):
        d = np.asarray(d)
        a.plot(d, i + rng.uniform(-0.22, 0.22, len(d)), "o", ms=2, color=BLUE, alpha=0.45, mew=0)
        a.plot([np.median(d)] * 2, [i - 0.32, i + 0.32], color=INK, lw=1.4)
    a.axvline(0, color=ORANGE, lw=0.8, ls="--")
    a.set_yticks(range(len(us_changes)), list(us_changes), fontsize=5.9)
    a.set_ylim(len(us_changes) - 0.5, -0.5)
    a.set_xlabel("score change per series (%)\nleft of 0: self-tuning is better", fontsize=5.8, labelpad=1)
    a.set_title("(a) US 2023, 92 series", fontsize=6.3, pad=2.5)
    y = np.arange(len(site_names))
    for ax, (without, with_), title, label in ((b, score, "(b) Australia: score", "day-ahead score\n(lower is better)"),
                                               (c, large, "(c) Large changes", "coverage (%),\ntarget 90")):
        without, with_ = np.asarray(without), np.asarray(with_)
        ax.hlines(y, np.minimum(without, with_), np.maximum(without, with_), color=GRID, lw=1.4)
        ax.plot(without, y, "o", ms=3, color=ORANGE, mew=0, label="without weather forecast")
        ax.plot(with_, y, "s", ms=3, color=BLUE, mew=0, label="with weather forecast")
        ax.set_title(title, fontsize=6.3, pad=2.5)
        ax.set_xlabel(label, fontsize=5.8, labelpad=1)
        ax.set_ylim(len(y) - 0.5, -0.5)
    c.axvline(90, color=INK, lw=0.7, ls=":")
    c.set_xlim(58, 93)
    groups = [[i for i, n in enumerate(site_names) if n.startswith(p)] for p in ("S", "W")]
    b.set_yticks([np.mean(g) for g in groups], [f"solar ({len(groups[0])})", f"wind ({len(groups[1])})"], fontsize=5.7)
    for ax in (b, c):
        ax.axhline(groups[0][-1] + 0.5, color=MUTED, lw=0.4)
    c.set_yticks(y, [""] * len(y))
    for ax in (a, b, c):
        ax.tick_params(length=0, labelsize=5.7, pad=1.5)
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
    handles, labels = b.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower right", ncol=2, frameon=False, fontsize=5.8, bbox_to_anchor=(1.0, -0.02),
               handletextpad=0.2, columnspacing=1.0)
    fig.savefig(path)
    plt.close(fig)


def week(path, frame, year):
    """One week of day-ahead intervals: the full method (blue) against split conformal's fixed margins (dashed)."""
    plt.rcParams.update(STYLE)
    fig = plt.figure(figsize=(W / 25.4, 31 / 25.4))
    names = (("load", "(a) Load, PJM grid"), ("solar", "(b) Solar, California"), ("wind", "(c) Wind, Texas"))
    for i, (kind, title) in enumerate(names):
        ax = fig.add_axes((0.045 + 0.327 * i, 0.2, 0.29, 0.5))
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
        ax.tick_params(length=0, labelsize=5.7, pad=1.2)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_title(title, fontsize=6.6, pad=18)
        ours, base = (round(year[kind][m]["coverage"] * 100) for m in ("v3", "SCP"))
        gain = (year[kind]["v3"]["winkler"] / year[kind]["SCP"]["winkler"] - 1) * 100
        ax.text(0.5, 1.02, f"2023 coverage {ours} % (fixed: {base} %)\nscore {abs(gain):.0f} % lower than fixed", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=5.5, color=MUTED, linespacing=1.25)
        if i == 0:
            ax.text(-0.02, 1.02, "GW", transform=ax.transAxes, fontsize=5.5, color=MUTED, ha="right", va="bottom")
    fig.legend([obs, band, fixed], ["observed", "90 % interval, full method", "90 % interval, fixed margins (split conformal)"],
               loc="lower center", ncol=3, frameon=False, fontsize=5.8, bbox_to_anchor=(0.5, -0.03),
               handletextpad=0.4, columnspacing=1.4, handlelength=1.8)
    fig.savefig(path)
    plt.close(fig)
