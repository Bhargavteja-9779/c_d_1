"""Build the v2 manuscript (DOCX, then PDF). Every reported result is read from ../results/v2."""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pypandoc
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import docx_style                                                                   # noqa: E402
from build_manuscript import caption_numbers, finalise_references, md_table, md as md_v1   # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES, FIG, OUT = (os.path.join(ROOT, *d) for d in (("results", "v2"), ("figures", "v2"), ("manuscript", "v2")))

res = pd.read_csv(os.path.join(RES, "confirmation_raw.csv"))
stress = pd.read_csv(os.path.join(RES, "confirmation_stress.csv"))
base = pd.read_csv(os.path.join(RES, "confirmation_base.csv"))
alt = pd.read_csv(os.path.join(RES, "confirmation_forecasters.csv"))
series = pd.read_csv(os.path.join(RES, "confirmation_series.csv"))
stat = json.load(open(os.path.join(RES, "confirmation_statistics.json")))
sel = json.load(open(os.path.join(RES, "selected_v2.json")))
cfg = json.load(open(os.path.join(HERE, "..", "config", "config.json")))

P = "TSK-agg"
assert sel["proposed"] == P and stat["success"], "results changed; the text must be rewritten"
beta, share = sel["params"][P]["beta"], sel["params"][P]["share"]
inc = series[series.included]
N_CONF, N_TASKS = len(inc), 2 * len(inc)
COUNT = inc.kind.value_counts().to_dict()
N_DEV = sum(len(v) for v in cfg["series"].values())
COLS = ["coverage", "width", "winkler", "gap_heldout", "gap_regime", "lce168"]
seed0 = res[res.seed == cfg["seeds"][0]]
M = {p: res[res.period == p].groupby("method")[COLS].mean() for p in ("test2019", "shift2020")}
A = {p: seed0[seed0.period == p].groupby("method")[COLS].mean() for p in ("test2019", "shift2020")}
T, S = M["test2019"], M["shift2020"]
timing = {r["method"]: r["us_per_interval"] for r in stat["timing"]}

NAMES = {"QR": "Quantile regression (no calibration)", "SCP": "Split CP", "RollingCP": "Rolling-window CP",
         "WeightedCP": "Recency-weighted CP [6]", "KernelCP": "Context-kernel CP (after [11])",
         "ACI": "ACI [4]", "PID": "PI control [5]", "QT": "Quantile tracker [5]",
         "NormQT": "Normalised-score tracker", "CQR-QT": "CQR [7] + tracker", "LinQT": "Linear tracker [18]",
         "CrispQT": "Crisp-regime tracker", "FuzzCal": "Fixed-step fuzzy (zero-order)",
         "AggQT": "Aggregated tracker (after [26])", "Betting": "Parameter-free betting (after [29])",
         P: "**Self-tuning fuzzy (proposed)**"}


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def f(x, d=4):
    return f"{x:.{d}f}"


def pcell(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def pval(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.2f}"


def cmp(baseline, period="test2019"):
    for fam in ("primary", "secondary"):
        for r in stat[f"{fam}_{period}"]:
            if r["baseline"] == baseline:
                return r
    raise KeyError(baseline)


def med(a, b, period="test2019", data=None):
    """Median per-series change in Winkler score of a relative to b (first seed), wins, uncorrected p."""
    d = seed0 if data is None else data
    t = d[d.period == period].groupby(["method", "series"]).winkler.mean()
    x, y = t[a], t[b]
    return float(np.median((x / y - 1) * 100)), int((x < y).sum()), float(stats.wilcoxon(x - y).pvalue)


def gap_test(other, col):
    t = res[res.period == "test2019"]
    t = t[t.seed == cfg["seeds"][0]].groupby(["method", "series"])[col].mean()
    d = t[P] - t[other]
    return int((d < 0).sum()), float(stats.wilcoxon(d).pvalue)


def st(scenario, level, method, col="coverage"):
    g = stress[(stress.scenario == scenario) & np.isclose(stress.level, level) & (stress.method == method)]
    assert len(g), (scenario, level, method)
    return float(g[col].mean())


def boot(baseline):
    return next(o for o in stat["block_bootstrap_test2019"] if o["baseline"] == baseline)


def alt_cmp(model, other):
    g = alt[alt.model == model]
    s = g.groupby(["method", "series"]).winkler.mean()
    x, y = s[P], s[other]
    return float(np.median((x / y - 1) * 100)), int((x < y).sum()), float(stats.wilcoxon(x - y).pvalue)


b = base.groupby(["kind", "h"])[["nmae", "persistence_nmae", "bias"]].mean()
kinds = res[res.period == "test2019"].groupby(["method", "kind"]).winkler.mean()
hz = res[res.period == "test2019"].groupby(["method", "h"]).winkler.mean()
pers = res[res.period == "test2019"].groupby(["method", "series"]).winkler.mean()
worst_vs_fz = float(((pers[P] / pers["FuzzCal"] - 1) * 100).max())
kind_med = {(k, m): med(P, m, data=res[res.kind == k]) for k in ("load", "wind", "solar")
            for m in ("FuzzCal", "AggQT", "Betting")}
h_med = {(h, m): med(P, m, data=res[res.h == h]) for h in (1, 24) for m in ("FuzzCal", "AggQT", "Betting")}

# statements made in the text, checked against the data
assert cmp("AggLin")["p_holm"] > 0.05 and cmp("TSK-agg-global")["p_holm"] > 0.05
assert cmp("AggLin", "shift2020")["p_holm"] > 0.05
assert T.gap_heldout[P] > T.gap_heldout["FuzzCal"] and T.gap_regime[P] > T.gap_regime["FuzzCal"]
assert st("error_scale_shift", 2.0, P) < st("error_scale_shift", 2.0, "ACI")
assert base.groupby("h").nmae.mean().size == 2
assert alt[alt.model == "ridge"].base_nmae.mean() < base.nmae.mean()
assert alt_cmp("ridge", "AggLin")[2] < 0.05 < alt_cmp("mlp", "AggLin")[2]

# ------------------------------------------------------------------ tables
data_rows = [[f"{kind.capitalize()} ({COUNT[kind]})", h, pct(b.nmae[kind, h]), pct(b.persistence_nmae[kind, h]),
              pct(b.bias[kind, h])] for kind in ("load", "wind", "solar") for h in (1, 24)]
table_data = md_table(["Type (series)", "h", "Base %", "Persistence %", "Bias %"], data_rows,
                      "Base-forecaster mean absolute error on the confirmation series, 2019, with persistence "
                      "(lag 1 for h = 1, lag 24 for h = 24) for comparison. All in percent of the training-period "
                      "99.5th percentile.")
CODES = {k: ", ".join(inc[inc.kind == k].country) for k in ("load", "wind", "solar")}


DEV_CC = ", ".join(sorted({c for v in cfg["series"].values() for c in v}))


def prim_rows():
    rows = []
    for m, label in (("FuzzCal", "Fixed-step fuzzy"), ("AggQT", "Aggregated tracker"),
                     ("Betting", "Parameter-free betting")):
        for period, plabel in (("test2019", "2019"), ("shift2020", "2020")):
            r = cmp(m, period)
            rows.append([label, plabel, f"{r['median_rel_percent']:+.2f}",
                         f"[{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]", f"{r['wins']}/{r['n_series']}",
                         pcell(r["p_holm"])])
    return rows


table_prim = md_table(["Proposed versus", "Year", "Median Δ %", "95 % CI", "Series won", "Holm p"], prim_rows(),
                      "The three pre-specified primary comparisons (2019 rows) and the same comparisons on "
                      "January–September 2020. Δ is the per-series change in Winkler score; negative favours the "
                      "proposed method.")

order = ["QR", "SCP", "RollingCP", "WeightedCP", "KernelCP", "ACI", "PID", "QT", "NormQT", "CQR-QT", "LinQT",
         "CrispQT", "AggQT", "Betting", "FuzzCal", P]
main_rows = [[NAMES[m], pct(T.coverage[m]), f(T.width[m], 3), f(T.winkler[m]), f(S.winkler[m]),
              pct(T.gap_heldout[m], 2), pct(T.gap_regime[m], 2)] for m in order]
table_main = md_table(["Method", "Cov. %", "Width", "Winkler 2019", "Winkler 2020", "Held-out gap",
                       "Regime gap"], main_rows,
                      f"Means over {N_TASKS} confirmation tasks and five seeds. Coverage, width and gaps refer to "
                      "2019; nominal coverage is 90 %. Lower Winkler scores and gaps are better.")

kh = [[NAMES[m]] + [f(kinds[m, k]) for k in ("load", "wind", "solar")] + [f(hz[m, 1]), f(hz[m, 24])]
      for m in ["SCP", "ACI", "QT", "LinQT", "AggQT", "Betting", "FuzzCal", P]]
table_kind = md_table(["Method", "Load", "Wind", "Solar", "h = 1", "h = 24"], kh,
                      "Mean 2019 Winkler score by series type and horizon.")

ingredients = [("TSK-avg", "no", "Fuzzy", "Linear", "Plain average"), ("TSK-fixed", "no", "Fuzzy", "Linear", "Fixed step"),
               ("TSK-imbalance", "yes", "Fuzzy", "Linear", "Miss-imbalance gain"),
               ("AggQT", "yes", "None", "Constant", "Shared weights"),
               ("AggFuzz", "yes", "Fuzzy", "Constant", "Per-rule weights"),
               ("AggLin", "yes", "None", "Linear", "Shared weights"),
               ("TSK-agg-global", "yes", "Fuzzy", "Linear", "Shared weights"),
               (P, "yes", "Fuzzy", "Linear", "Per-rule weights (proposed)")]
abl_rows = []
for m, _, rules, cons, how in ingredients:
    vs = "–" if m == P else f"{med(P, m)[0]:+.2f} ({med(P, m)[1]}/{N_CONF})"
    hp = "–" if m == P else pcell(cmp(m)["p_holm"])
    abl_rows.append([rules, cons, how, pct(A["test2019"].coverage[m]), f(A["test2019"].winkler[m]),
                     pct(A["test2019"].gap_regime[m], 2), vs, hp])
table_abl = md_table(["Rules", "Form", "Step control", "Cov. %", "Score", "Gap", "Δ % (won)", "p"], abl_rows,
                     "Which ingredient matters (2019, first seed). Form: rule output is constant or linear in the "
                     "inputs. Score: Winkler. Gap: regime gap. Δ: median per-series change of the proposed method "
                     "against the row (series won). p: Holm-corrected; the aggregated-tracker row (no rules, constant) is from the primary family.")

stress_methods = [("ACI", "ACI"), ("QT", "Tracker"), ("LinQT", "Linear"), ("Betting", "Betting"),
                  ("FuzzCal", "Fixed-step"), ("AggLin", "Agg. linear"), (P, "Proposed")]


def cw(method, scenario, level):
    return f"{pct(st(scenario, level, method))} / {f(st(scenario, level, method, 'winkler'), 3)}"


stress_rows = [[n, cw(m, "error_scale_shift", 1.5), cw(m, "error_scale_shift", 2.0), cw(m, "missing_feedback", 0.5),
                pct(st("top10_ramp", 0, m))] for m, n in stress_methods]
table_stress = md_table(["Method", "Errors × 1.5", "Errors × 2", "50 % lost", "Ramps"], stress_rows,
                        "Stress tests: coverage % / Winkler score (first seed). Error-scale columns: errors "
                        "multiplied from July 2019, scored July–December. 50 % lost: half of the feedback withheld. "
                        "Ramps: coverage % in the 10 % of hours with the largest realised change.")

alt_rows = []
for model, label in (("ridge", "Ridge regression"), ("mlp", "Neural network (MLP)")):
    g = alt[alt.model == model]
    for other, oname in (("FuzzCal", "Fixed-step fuzzy"), ("Betting", "Betting"), ("LinQT", "Linear tracker"),
                         ("AggLin", "Aggregated linear")):
        m_, w_, p_ = alt_cmp(model, other)
        alt_rows.append([label if other == "FuzzCal" else "", oname, f"{m_:+.2f}", f"{w_}/{N_CONF}", pcell(p_)])
table_alt = md_table(["Base forecaster", "Proposed versus", "Median Δ %", "Series won", "p (uncorrected)"],
                     alt_rows, "Post-hoc check with two other base forecasters (2019, first seed).")

cost_rows = [[NAMES[m].replace("*", ""), f(timing[m], 0)] for m in
             ["QT", "LinQT", "FuzzCal", "AggQT", P, "Betting", "KernelCP"]]
table_cost = md_table(["Method", "µs per interval"], cost_rows,
                      "Online cost of one two-sided interval (Python/NumPy, one CPU core).")

# ------------------------------------------------------------------ text
p1, p2, p3 = cmp("FuzzCal"), cmp("AggQT"), cmp("Betting")
al, gl = cmp("AggLin"), cmp("TSK-agg-global")
al20 = cmp("AggLin", "shift2020")
bb = boot("AggLin")
held_w, held_p = gap_test("FuzzCal", "gap_heldout")
reg_lin_w, reg_lin_p = gap_test("AggLin", "gap_regime")
r_f, r_b = alt_cmp("ridge", "FuzzCal"), alt_cmp("ridge", "Betting")
ramp = st("top10_ramp", 0, P)

body = f"""---
title: "Self-Tuning Takagi–Sugeno Calibration of Prediction Intervals for Load, Wind and Solar Forecasting: A Pre-Specified Test on Unused Series"
author: "[Author Name(s)]^1^ — [Department, Institution, City, Country] — Corresponding author: [email]"
---

# Abstract {{-}}

Online calibrators turn any point forecast into a prediction interval, but their step size must be chosen in advance
and a single threshold ignores operating conditions. We propose a first-order Takagi–Sugeno fuzzy calibrator in which
every rule learns which of eight step sizes to trust, using only feedback that has arrived by the time the forecast is
issued. Design choices were made on {N_DEV} European load, wind and solar series up to 2018. The success criteria were
then committed to a public repository before the method was evaluated on {N_CONF} series not used in development. On
2019 data all three primary criteria were met: the Winkler interval score fell by a median of
{abs(p1['median_rel_percent']):.1f} % against a fixed-step fuzzy calibrator, {abs(p2['median_rel_percent']):.1f} %
against an aggregated single-threshold tracker and {abs(p3['median_rel_percent']):.1f} % against parameter-free
group-conditional betting, with {pct(T.coverage[P])} % coverage at a nominal 90 %. Component analysis shows that the
gain comes from online aggregation of step sizes combined with linear rule consequents. The fuzzy partition itself
adds no significant gain over a self-tuned linear calibrator (median {al['median_rel_percent']:+.2f} %). The method
covers the largest changes poorly ({pct(ramp)} %) and its coverage is less even across conditions than that of the
fixed-step fuzzy calibrator.

**Keywords:** probabilistic forecasting; conformal prediction; Takagi–Sugeno fuzzy system; online learning; expert
aggregation; renewable energy; smart grid.

# 1. Introduction

Reserve sizing, unit commitment and storage scheduling depend on how uncertain a load or renewable forecast is [1].
A useful interval covers the outcome with its stated probability and is as narrow as possible, which the Winkler
(interval) score rewards [2]. Online calibrators such as adaptive conformal inference (ACI) [4] and conformal
quantile tracking [5] adjust a threshold after every miss, so they work on top of any forecaster and do not require
exchangeable data. Two practical weaknesses remain. The step size controls how fast the interval reacts and has to be
fixed before the conditions it will face are known. And one threshold cannot be both wide in turbulent conditions and
narrow in calm ones.

Fuzzy rules [3, 20] describe operating conditions with overlapping, readable regions, and first-order Takagi–Sugeno
consequents let the offset vary smoothly within them. Aggregating several step sizes online [26, 9] removes the need
to choose one. We combine the two and ask:

- **RQ1.** Does a self-tuning fuzzy calibrator improve the interval score over a fixed-step fuzzy calibrator, an
  aggregated single-threshold tracker and a parameter-free group-conditional method?
- **RQ2.** Which ingredient is responsible: self-tuning, linear consequents, the fuzzy rules or per-rule weighting?
- **RQ3.** How does it behave across operating conditions, under distribution shift and with other forecasters?

The contributions are: (i) a first-order Takagi–Sugeno calibrator with per-rule aggregation of step sizes under
delayed feedback; (ii) a test with success criteria fixed in advance on {N_CONF} series that played no part in the
design; and (iii) a component analysis that reports which parts do not help. The building blocks are established and
no new conformal principle is claimed.

# 2. Related Work

**Online and weighted conformal prediction.** ACI adapts the miscoverage level after every error [4], and conformal
PID control tracks the score quantile directly [5]. Barber et al. weight calibration samples to limit coverage loss
when exchangeability fails [6]. EnbPI [8], HopCPT [10] and conformalized quantile regression (CQR) [7] offer other
routes to intervals.

**Choosing or removing the step size.** Zaffran et al. aggregate several adaptation rates for ACI [9]. Gibbs and
Candès tune ACI's step size over time to control regret on every local window [26]. The underlying tool, tracking the
best expert with a share of weight redistributed, is classical [27]. Bharti et al. remove the step size altogether
for group-conditional online conformal prediction, using a portfolio over overlapping, possibly soft, groups [29].
Localised online methods adapt calibration in covariate space [30]. Delayed feedback can be handled by running
interleaved copies of an online learner [31].

**Energy applications.** Context-weighted calibration has been used for renewable forecasts [11], group-conditional
asymmetric intervals for solar and wind [13], ACI for hour-ahead photovoltaic forecasting [14], and recent work
argues that ACI calibrates only weakly locally [12]. Fuzzy prediction-interval models have been used for microgrids
[22]. Group- and feature-conditional coverage guarantees exist in batch [15, 17] and online [16, 18] settings; a
fuzzy partition is one such feature class.

# 3. Method

## 3.1 Setting

Let $y_t$ be the normalised load or generation at hour $t$ and $\\hat y_t$ a point forecast issued at $t-h$ by any
model, with residual $s_t = y_t - \\hat y_t$. The interval for $y_t$ is issued at $t-h$, so only $s_i$ with
$i \\le t-h$ may be used. The target miscoverage is $\\alpha = 0.1$, split equally between the tails,
$a = \\alpha/2$. Each tail is calibrated separately; we describe the upper one, and the lower one uses $-s_t$.

## 3.2 Rules and consequents

Two inputs are known at issue time: the forecast level $z_{{1,t}} = \\hat y_t$ and the recent error size $z_{{2,t}}$,
the mean absolute value of the latest 24 observed residuals. Each has three triangular sets with centres at the 10th,
50th and 90th percentiles of the initialisation year and shoulders at the extremes. The nine firing strengths
$\\phi_{{r,t}}$ are products of memberships and sum to one. Rule $r$ has a first-order consequent
$\\theta_r^\\top x_t$, where $x_t = (1, \\tilde z_{{1,t}}, \\tilde z_{{2,t}})$ holds the inputs standardised with
initialisation-year statistics and clipped to three standard deviations.

## 3.3 Experts with different step sizes

Eight copies of the rule base run in parallel with relative step sizes $\\eta_{{0,k}}$ = 0.002, 0.005, 0.01, 0.02,
0.05, 0.1, 0.2 and 0.4. The absolute step is $\\eta_k = \\eta_{{0,k}} \\sigma_0$, with $\\sigma_0$ the standard
deviation of the initialisation residuals. Expert $k$ issues $q^{{(k)}}_t = \\sum_r \\phi_{{r,t}}\\,
\\theta_r^{{(k)\\top}} x_t$. When $y_i$ is observed it takes a pinball-loss gradient step [19] on its own miss
indicator $e^{{(k)}}_i$, equal to 1 if $s_i$ exceeds $q^{{(k)}}_i$ and 0 otherwise:

$$\\theta_r^{{(k)}} \\leftarrow \\theta_r^{{(k)}} + \\eta_k\\,(e^{{(k)}}_i - a)\\,\\phi_{{r,i}}\\,x_i .$$

Intercepts start at the initialisation-year quantile and slopes at zero.

## 3.4 Per-rule weights

Each rule keeps its own weights $w_{{r,k}}$ over the experts, initially equal. Let $L^{{(k)}}_i$ be the pinball loss
of expert $k$ at level $1-a$, divided by $\\sigma_0$. After observing $y_i$,

$$w_{{r,k}} \\propto w_{{r,k}} \\exp\\left(-\\beta\\,\\phi_{{r,i}}\\,L^{{(k)}}_i\\right),$$

followed by a fixed-share step [27], $w_{{r,k}} \\leftarrow (1-\\gamma\\phi_{{r,i}})\\,w_{{r,k}} +
\\gamma\\phi_{{r,i}}/8$. A rule therefore learns only when it fires. The issued offset is

$$q_t = \\sum_{{r=1}}^{{9}} \\phi_{{r,t}} \\sum_{{k=1}}^{{8}} w_{{r,k}}\\,\\theta_r^{{(k)\\top}} x_t ,$$

and the interval is $[\\hat y_t - q^{{lo}}_t,\\; \\hat y_t + q^{{up}}_t]$, with crossed bounds replaced by their
midpoint and bounds floored at zero. We use $\\beta$ = {beta:g} and $\\gamma$ = {share:g}. Time and memory per hour
are proportional to experts × rules × inputs.

![Structure of the self-tuning fuzzy calibrator. The base forecaster is not changed.]({FIG}/fig1_framework.png){{width=6.3in}}

## 3.5 What is and is not guaranteed

**Proposition 1.** Suppose $-B \\le s_i \\le B$, $\\lVert x_i \\rVert \\le X$ and $\\theta_1$ stacks the initial rule
parameters. Then every expert with step $\\eta$, after $T$ delayed updates, satisfies for every rule $r$

$$\\left\\lVert \\sum_{{i=1}}^{{T}} \\phi_{{i,r}}\\,(e_i - a)\\,x_i \\right\\rVert \\le
\\frac{{\\lVert\\theta_1\\rVert + \\sqrt{{\\lVert\\theta_1\\rVert^2 + T\\left(2\\eta B + (2h-1)\\eta^2 X^2\\right)}}}}{{\\eta}} .$$

*Proof.* Let $\\psi_i$ stack $\\phi_{{i,r}} x_i$ over the rules, so $\\lVert\\psi_i\\rVert \\le X$, and let
$g_i = e_i - a$. Then $\\lVert\\theta_{{i+1}}\\rVert^2 = \\lVert\\theta_i\\rVert^2 + 2\\eta g_i \\psi_i^\\top\\theta_i +
\\eta^2 g_i^2 \\lVert\\psi_i\\rVert^2$. The issued threshold $q_i$ missed at most the last $h-1$ updates, so
$\\psi_i^\\top\\theta_i = q_i + \\delta_i$ with $\\delta_i$ at most $(h-1)\\eta X^2$ in size. A miss implies
$q_i < B$ and a hit $q_i \\ge -B$, so $g_i q_i \\le B$. Hence each step adds at most
$2\\eta B + (2h-1)\\eta^2 X^2$ to the squared norm, and the claim follows from
$\\theta_{{T+1}} - \\theta_1 = \\eta \\sum_i g_i \\psi_i$. $\\square$

The first component of $x$ is 1, so each expert's firing-weighted miscoverage tends to $a$ for every rule that keeps
firing. The bound holds for the individual experts only. We prove **no coverage guarantee for the aggregated
output**; its coverage below is an empirical result.

# 4. Experimental Design

## 4.1 Data

Hourly actual load, wind and solar generation come from Open Power System Data, version 2020-10-06 [24, 25]. The
{N_DEV} development series are {len(cfg['series']['load'])} load, {len(cfg['series']['wind'])} wind and
{len(cfg['series']['solar'])} solar series from {DEV_CC}. The confirmation set is every other country-level load,
wind or solar series that is at least 99 % complete over 2015–2019 and January–September 2020 and averages at least
50 MW: {COUNT['load']} load series ({CODES['load']}), {COUNT['wind']} wind series ({CODES['wind']}) and {COUNT['solar']} solar
series ({CODES['solar']}). Only completeness and mean level
were inspected to select them. Each series is divided by its training-period 99.5th percentile, gaps of up to three
hours are forward-filled, and solar is scored in climatological daylight hours only.

{table_data}

LightGBM [23] forecasts each series at 1 h and 24 h from lags, rolling statistics and calendar terms, without weather
data. It is weak for day-ahead wind and solar, and for 1 h wind it is worse than persistence because capacity grew
after the training years. Section 5.5 therefore repeats the key comparisons with other forecasters.

## 4.2 Protocol

2015–2016 train the forecasters and 2017 initialises the calibrators and places the fuzzy sets. All design choices
used the development series up to the end of 2018. The criterion was the mean over tasks of the 2018 Winkler score
relative to the fixed-step fuzzy calibrator, averaged over clean data and data whose forecast errors were doubled
from July 2018. It selected per-rule expert aggregation ({f(sel['development'][P]['objective'], 3)}) over an
alternative that enlarges a rule's step when its misses are one-sided
({f(sel['development']['TSK-imbalance']['objective'], 3)}).

The protocol, the three primary comparisons and the success rule (median per-series improvement and Holm-corrected
p < 0.05 for all three) were committed to the public repository before any confirmation series was evaluated. One
amendment was made, also before evaluation: the betting baseline diverged at h = 24 in development, so it was given
interleaved copies, and the aggregation grid was extended because its optimum lay on the edge. This is a
time-stamped record in a repository, not registration with an independent registry. The 2019 and 2020 data of the
development series had been examined in earlier work, which is why they are not used for confirmation.

## 4.3 Baselines

Baselines are raw quantile regression; split, rolling-window and recency-weighted conformal prediction [6]; a
context-kernel method motivated by [11]; ACI [4]; the quantile tracker and its proportional–integral form [5]; a
normalised-score tracker; CQR [7] with a tracker; linear [18] and crisp-regime trackers; and the fixed-step
zero-order fuzzy calibrator. Two further baselines are our own adaptations, not the authors' code. The *aggregated
tracker* combines eight step sizes of a single threshold by exponential weights with fixed share, in the spirit of
[26], which instead works on ACI's miscoverage level. *Parameter-free betting* follows [29] with an intercept and the
nine fuzzy rules as groups, offset and scaled by initialisation statistics, and h interleaved copies [31]. Each
fixed-step method has one global step size chosen on the 2018 development data.

## 4.4 Metrics

We report coverage, width and the Winkler score $W_\\alpha = (u-l) + \\frac{{2}}{{\\alpha}}\\max(l-y,0) +
\\frac{{2}}{{\\alpha}}\\max(y-u,0)$ [2]. The *held-out gap* is the count-weighted absolute deviation from 90 %
coverage over hours of the day, months and forecast-ramp quintiles; the *regime gap* is the same over the nine crisp
regimes. The primary outcome is the 2019 Winkler score per series, averaged over horizons and five forecaster seeds,
compared by the Wilcoxon signed-rank test [21] with Holm correction. Component variants use the first seed.

# 5. Results

## 5.1 Primary comparisons (RQ1)

{table_prim}

All three criteria were met (Table 2). The proposed method scored better than the fixed-step fuzzy calibrator on
{p1['wins']} of {p1['n_series']} series; where it was worse, the difference was at most {worst_vs_fz:.1f} %. The
margin over betting is the smallest, and it narrows further in 2020 (median
{cmp('Betting', 'shift2020')['median_rel_percent']:+.2f} %).

![Change in 2019 Winkler score of the proposed method against the three primary baselines on each confirmation series.]({FIG}/fig2_per_series.png){{width=5.9in}}

{table_main}

The proposed method has the lowest mean Winkler score in both years (Table 3). Its coverage,
{pct(T.coverage[P])} %, is slightly above nominal. Split CP and uncalibrated quantile regression under-cover badly
({pct(T.coverage['SCP'])} % and {pct(T.coverage['QR'])} %).

{table_kind}

The improvement over the fixed-step calibrator is present for load (median {kind_med['load', 'FuzzCal'][0]:+.1f} %)
and wind ({kind_med['wind', 'FuzzCal'][0]:+.1f} %) but not clearly for the {COUNT['solar']} solar series
({kind_med['solar', 'FuzzCal'][0]:+.1f} %). Per series it is similar at both horizons
({h_med[1, 'FuzzCal'][0]:+.1f} % at 1 h, {h_med[24, 'FuzzCal'][0]:+.1f} % at 24 h), although in absolute terms the
mean score falls far more at 1 h (Table 4).

## 5.2 Which ingredient matters (RQ2)

{table_abl}

![Effect of each ingredient: median per-series change in Winkler score relative to the fixed-step fuzzy calibrator.]({FIG}/fig3_ingredients.png){{width=6.3in}}

**Self-tuning is needed and must be learned.** With the same linear fuzzy consequents, learned expert weights beat a
single fixed step by a median {abs(med(P, 'TSK-fixed')[0]):.1f} % and a plain average of the experts by
{abs(med(P, 'TSK-avg')[0]):.1f} %. Linear consequents with a fixed step are in fact slightly worse than the simpler
zero-order calibrator, so linear consequents pay off only when the step size is learned.

**Linear consequents help** (median {med(P, 'AggFuzz')[0]:+.2f} % against constant consequents).

**The fuzzy rules add little to the score.** A self-tuned linear calibrator without rules is statistically
indistinguishable (median {al['median_rel_percent']:+.2f} %, {al['wins']}/{al['n_series']} series, Holm
{pval(al['p_holm'])}; 2020: {al20['median_rel_percent']:+.2f} %, {pval(al20['p_holm'])}). A time-block bootstrap of
the mean difference favours the rules by {abs(bb['relative_percent']):.1f} % (95 % interval excluding zero), but the
advantage is not consistent across series. **Per-rule weighting adds nothing** over one shared set of weights (median
{gl['median_rel_percent']:+.2f} %, {pval(gl['p_holm'])}). We had expected both to matter.

## 5.3 Coverage across conditions (RQ3)

The better score does not bring more even coverage. The held-out gap is {pct(T.gap_heldout[P], 2)} points against
{pct(T.gap_heldout['FuzzCal'], 2)} for the fixed-step fuzzy calibrator (smaller on {held_w} of {N_CONF} series,
{pval(held_p)}), and the regime gap is {pct(T.gap_regime[P], 2)} against {pct(T.gap_regime['FuzzCal'], 2)}. Against
the self-tuned linear calibrator the rules do reduce the regime gap ({pct(A['test2019'].gap_regime[P], 2)} against
{pct(A['test2019'].gap_regime['AggLin'], 2)} points, smaller on {reg_lin_w} of {N_CONF} series, {pval(reg_lin_p)}).
The regimes are built from the rule inputs, so this is a check of design intent rather than conditional coverage in
general. A user who values even coverage more than a narrow average interval may prefer the fixed-step fuzzy
calibrator.

## 5.4 Shift, lost feedback and large changes (RQ3)

{table_stress}

When errors double abruptly, the proposed method covers {pct(st('error_scale_shift', 2.0, P))} %, a little more than
the fixed-step calibrator ({pct(st('error_scale_shift', 2.0, 'FuzzCal'))} %) and well above betting
({pct(st('error_scale_shift', 2.0, 'Betting'))} %), but below ACI
({pct(st('error_scale_shift', 2.0, 'ACI'))} %) and level with the single-threshold tracker
({pct(st('error_scale_shift', 2.0, 'QT'))} %). No method averaged 90 % over the six months scored. With half the
feedback lost its score changes little. In the 10 % of hours with the largest realised change, it covers only
{pct(ramp)} %, no better than the fixed-step calibrator ({pct(st('top10_ramp', 0, 'FuzzCal'))} %). Self-tuning does
not anticipate ramps; that needs inputs that carry warning, such as weather forecasts. In the natural shift of 2020,
split CP falls to {pct(S.coverage['SCP'])} % coverage while the proposed method keeps {pct(S.coverage[P])} %.

## 5.5 Dependence on the base forecaster

{table_alt}

Ridge regression is more accurate than LightGBM on these series (mean error
{pct(alt[alt.model == 'ridge'].base_nmae.mean())} % against {pct(base.nmae.mean())} %), since it extrapolates under
capacity growth. With it the advantage persists but shrinks: {abs(r_f[0]):.1f} % over the fixed-step calibrator and
{abs(r_b[0]):.1f} % over betting ({r_b[1]} of {N_CONF} series). Part of the gain with LightGBM is therefore likely to
come from correcting a weak forecaster. Against the aggregated linear calibrator the rules give a small gain with
ridge regression and none with the network. This analysis was not pre-specified.

## 5.6 Cost

{table_cost}

Self-tuning costs about {timing[P] / timing['FuzzCal']:.0f} times as much as the fixed-step calibrator, about
{timing[P]:.0f} µs per interval. This is negligible for hourly operation.

# 6. Discussion and Limitations

**RQ1:** yes; all three pre-specified comparisons favour the self-tuning fuzzy calibrator, by 2 to 6 % in median
interval score. **RQ2:** learned aggregation of step sizes and linear consequents account for the gain; the fuzzy
partition and per-rule weighting contribute little or nothing to the score. **RQ3:** coverage stays close to nominal
under lost feedback and the 2020 shift, but not under abrupt error growth or during large changes, and it is less even
than with the fixed-step fuzzy calibrator.

For practice, a self-tuned linear calibrator is the simpler choice when only the interval score matters. The rules are
worth their nine-fold size when an operator wants to inspect offsets by operating condition, or wants more even
coverage across those conditions than the linear form gives.

Limitations: (i) no weather inputs, and a base forecaster that is weak for wind and solar; (ii) no coverage
guarantee for the aggregated output; (iii) the aggregated and betting baselines are our adaptations, and betting uses
constant rather than linear consequents (with constant consequents on both sides, aggregation beats betting by a
median of only {abs(med('AggFuzz', 'Betting')[0]):.1f} %); (iv) the confirmation series are new, but they come from the same data source
and calendar period as the development series and neighbouring countries share weather, so they are not fully
independent evidence; (v) national aggregates only; (vi) HopCPT [10] and deep probabilistic forecasters were not
evaluated; (vii) two rule inputs only.

# 7. Conclusion

A Takagi–Sugeno calibrator that learns its step size online improved the interval score on {N_CONF} series that had
no part in its design, against a fixed-step fuzzy calibrator, an aggregated tracker and a parameter-free method. The
improvement is modest and comes mainly from self-tuning with linear consequents, not from fuzziness. Future work
should add weather-forecast inputs to address ramps and study coverage guarantees for the aggregated output.

# Declarations {{-}}

**Data availability.** The data are public [25]. Code, protocol, configuration and result files are available at
https://github.com/Bhargavteja-9779/c_d_1.

**Use of generative AI.** An AI assistant (Claude, Anthropic) was used to help design the study, write and run the
code, and draft the manuscript. The authors must verify the content and take responsibility for it.
*[Authors: confirm or revise this statement according to the publisher's policy before submission.]*

**Competing interests.** *[To be completed by the authors.]* **Funding.** *[To be completed by the authors.]*
"""

refs_v1 = md_v1.split("# References {-}")[1].strip().split("\n\n")
new_refs = {
    9: "M. Zaffran, O. Féron, Y. Goude, J. Josse, A. Dieuleveut, \"Adaptive conformal predictions for time series,\" "
       "in *Proc. 39th Int. Conf. on Machine Learning*, PMLR 162, 2022, pp. 25834–25866.",
    26: "I. Gibbs, E.J. Candès, \"Conformal inference for online prediction with arbitrary distribution shifts,\" "
        "*J. Mach. Learn. Res.*, vol. 25, no. 162, pp. 1–36, 2024.",
    27: "M. Herbster, M.K. Warmuth, \"Tracking the best expert,\" *Mach. Learn.*, vol. 32, pp. 151–178, 1998. "
        "doi:10.1023/A:1007424614876",
    29: "B. Bharti, A. Pal, J. Teneggi, J. Sulam, \"Parameter-free and group conditional online conformal "
        "prediction,\" arXiv:2606.00419, 2026.",
    30: "Y. Lai, G. Raskutti, \"Online localized conformal prediction,\" arXiv:2605.05497, 2026.",
    31: "M.J. Weinberger, E. Ordentlich, \"On delayed prediction of individual sequences,\" *IEEE Trans. Inf. "
        "Theory*, vol. 48, no. 7, pp. 1959–1976, 2002. doi:10.1109/TIT.2002.1013136",
}
entries = [r for r in refs_v1 if not r.startswith("[9] ")] + [f"[{k}] {v}" for k, v in new_refs.items()]
md = body + "\n# References {-}\n\n" + "\n\n".join(entries) + "\n"


def main():
    os.makedirs(OUT, exist_ok=True)
    text = finalise_references(caption_numbers(md))
    src = os.path.join(OUT, "manuscript_source.md")
    open(src, "w").write(text)
    ref = os.path.join(OUT, "_reference.docx")
    docx_style.reference(ref)
    docx = os.path.join(OUT, "SelfTuningFuzzy_SAGAR2027_Manuscript.docx")
    pypandoc.convert_file(src, "docx", format="markdown+tex_math_dollars+pipe_tables+implicit_figures+table_captions",
                          outputfile=docx, extra_args=[f"--reference-doc={ref}"])
    docx_style.postprocess(docx)
    os.remove(ref)
    soffice = shutil.which("soffice")
    if soffice:
        subprocess.run([soffice, "--headless", "--convert-to", "pdf", "--outdir", OUT, docx], check=True,
                       capture_output=True)
    print("written", docx)


if __name__ == "__main__":
    main()
