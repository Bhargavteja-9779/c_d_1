"""Build the manuscript (DOCX, then PDF). Every reported number is read from ../results."""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pypandoc

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import docx_style                                                     # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES, FIG, OUT = (os.path.join(ROOT, d) for d in ("results", "figures", "manuscript"))

res = pd.read_csv(os.path.join(RES, "raw_results.csv"))
rob = pd.read_csv(os.path.join(RES, "robustness.csv"))
eff = pd.read_csv(os.path.join(RES, "efficiency.csv")).set_index("method")
base = pd.read_csv(os.path.join(RES, "base_forecasts.csv"))
err = pd.read_csv(os.path.join(RES, "error_analysis.csv"))
sens = pd.read_csv(os.path.join(RES, "sensitivity_2019.csv")).groupby(["method", "eta"]).winkler.mean()
bcor = pd.read_csv(os.path.join(RES, "bias_correction_2019.csv"))
stat = json.load(open(os.path.join(RES, "statistics.json")))
par = json.load(open(os.path.join(RES, "selected_params.json")))
cfg = json.load(open(os.path.join(HERE, "..", "config", "config.json")))

COLS = ["coverage", "width", "winkler", "gap_heldout", "gap_regime", "lce168"]
M = {p: res[res.period == p].groupby("method")[COLS].mean() for p in ("test2019", "shift2020")}
T, S = M["test2019"], M["shift2020"]
seed0 = res[(res.seed == cfg["seeds"][0]) & (res.period == "test2019")]
A = seed0.groupby("method")[COLS].mean()
N_TASKS = len(base)
N_SERIES = base.series.nunique()

NAMES = {"QR": "Quantile regression (no calibration)", "SCP": "Split CP", "RollingCP": "Rolling-window CP",
         "WeightedCP": "Recency-weighted CP [6]", "KernelCP": "Context-kernel CP (after [11])",
         "ACI": "ACI [4]", "PID": "PI control [5]", "QT": "Quantile tracker [5]",
         "NormQT": "Normalised-score tracker", "CQR-QT": "CQR [7] + tracker", "LinQT": "Linear tracker [18]",
         "CrispQT": "Crisp-regime tracker", "FuzzCal": "FuzzCal (proposed)"}


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def f(x, d=4):
    return f"{x:.{d}f}"


def rel(a, b):
    return 100 * (a / b - 1)


def md_table(header, rows, caption):
    out = [f"Table: {caption}", "", "| " + " | ".join(header) + " |",
           "|:" + "-" * 30 + "|" + "|".join("-" * 10 + ":" for _ in header[1:]) + "|"]
    out += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(out) + "\n"


def paired(metric, period, baseline):
    for o in stat["paired_across_series"]:
        if (o["metric"], o["period"], o["baseline"]) == (metric, period, baseline):
            return o
    raise KeyError(baseline)


def boot(baseline):
    return next(o for o in stat["block_bootstrap_test2019"] if o["baseline"] == baseline)


def pval(p):
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def pcell(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def robm(scenario, level, method, col="coverage"):
    g = rob[(rob.scenario == scenario) & (np.isclose(pd.to_numeric(rob.level, errors="coerce"), level))
            if not isinstance(level, str) else (rob.scenario == scenario) & (rob.level.astype(str) == level)]
    return float(g[g.method == method][col].mean())


def errcov(group, level, method, **flt):
    g = err[(err.group == group) & (err.level == level) & (err.method == method)]
    for k, v in flt.items():
        g = g[g[k] == v]
    return g.covered.sum() / g.n.sum()


# ------------------------------------------------------------------ derived quantities used in text
others = [m for m in T.index if m in NAMES and m != "FuzzCal"]
best_other = T.loc[others, "winkler"].idxmin()
best_nonreg = T.loc[[m for m in others if m not in ("LinQT", "CrispQT", "KernelCP")], "winkler"].idxmin()
reg_cov = {m: [errcov("regime", g, m) for g in range(9)] for m in ("SCP", "QT", "LinQT", "FuzzCal")}
kinds = res[res.period == "test2019"].groupby(["method", "kind"]).winkler.mean()
hz = res[res.period == "test2019"].groupby(["method", "h"])[["winkler", "coverage"]].mean()
b = base.groupby(["kind", "h"])[["nmae", "persistence_nmae", "bias"]].mean()

# per-task paired comparison (seed 0)
W = seed0.groupby(["series", "h", "method"]).winkler.mean().unstack()
wins = {m: int((W["FuzzCal"] < W[m]).sum()) for m in W.columns if m != "FuzzCal"}

def good_range(method, tol=1.02):
    """Step sizes whose 2019 Winkler score is within 2 % of that method's best."""
    s = sens[method]
    ok = s[s <= tol * s.min()].index
    return ok.min(), ok.max()


bc = bcor.groupby("method").winkler.mean()


def bc_wins(method):
    x = bcor[bcor.method == method].set_index(["series", "h"]).winkler
    return int((W["FuzzCal"] < x.reindex(W.index)).sum())


def per_series_tuned(method):
    """Step size chosen separately for every task on 2018, scored on 2019 (first seed)."""
    t = pd.read_csv(os.path.join(RES, "tuning_2018.csv"))
    g = t[t.method == method]
    best = g.loc[g.groupby(["series", "h"]).winkler.idxmin(), ["series", "h", "param"]]
    s = pd.read_csv(os.path.join(RES, "sensitivity_2019.csv"))
    x = best.merge(s[s.method == method], left_on=["series", "h", "param"], right_on=["series", "h", "eta"])
    assert len(x) == N_TASKS
    return x.set_index(["series", "h"]).winkler


PS = {m: per_series_tuned(m) for m in ("QT", "LinQT", "CrispQT", "FuzzCal")}


def ps_test(method):
    from scipy import stats as st
    d = (PS["FuzzCal"] / PS[method] - 1).groupby("series").mean() * 100
    return float(d.median()), int((d < 0).sum()), float(st.wilcoxon(d).pvalue)


same_load_only = all(par["all_tasks"][m] == par["load_only"][m] for m in ("FuzzCal", "LinQT", "QT"))
assert same_load_only, "load-only selection now differs; rewrite the generalisation paragraph"


# ------------------------------------------------------------------ tables
main_order = ["QR", "SCP", "RollingCP", "WeightedCP", "KernelCP", "ACI", "PID", "QT", "NormQT", "CQR-QT",
              "LinQT", "CrispQT", "FuzzCal"]


def bold(m, s):
    return f"**{s}**" if m == "FuzzCal" else s


def main_table(X, caption):
    rows = [[bold(m, NAMES[m]), pct(X.coverage[m]), f(X.width[m], 3), bold(m, f(X.winkler[m])),
             pct(X.gap_heldout[m], 2), pct(X.gap_regime[m], 2), pct(X.lce168[m], 2)] for m in main_order]
    return md_table(["Method", "Cov. %", "Width", "Winkler", "Held-out gap", "Regime gap", "Local err."],
                    rows, caption)


data_rows = []
for kind in ("load", "wind", "solar"):
    ccs = ", ".join(cfg["series"][kind])
    for h in cfg["horizons"]:
        data_rows.append([kind.capitalize(), ccs if h == 1 else "(same)", h, pct(b.nmae[kind, h]),
                          pct(b.persistence_nmae[kind, h]), pct(b.bias[kind, h])])
table_data = md_table(["Type", "Countries", "h", "Base nMAE %", "Persistence nMAE %", "Base bias %"],
                      data_rows, "Series and base-forecaster accuracy on the 2019 test year (errors relative "
                      "to the training-period 99.5th percentile; persistence uses lag 1 for h = 1 and lag 24 "
                      "for h = 24).")

kind_rows = [[bold(m, NAMES[m])] + [bold(m, f(kinds[m, k])) for k in ("load", "wind", "solar")]
             + [f(hz.winkler[m, 1]), f(hz.winkler[m, 24])] for m in main_order]
table_kind = md_table(["Method", "Load", "Wind", "Solar", "h = 1", "h = 24"], kind_rows,
                      "Mean Winkler score on 2019 by series type and horizon (lower is better).")

stat_base = ["SCP", "RollingCP", "WeightedCP", "KernelCP", "ACI", "PID", "QT", "NormQT", "CQR-QT", "LinQT",
             "CrispQT"]
stat_rows = []
for m in stat_base:
    o, bb = paired("winkler", "test2019", m), boot(m)
    stat_rows.append([NAMES[m], f"{o['median_diff']:+.2f}", f"{o['wins']}/{o['n_series']}", pcell(o["p_holm"]),
                      f(o["rank_biserial"], 2), f"{1000 * bb['mean_diff']:+.1f}",
                      f"[{1000 * bb['ci95'][0]:+.1f}, {1000 * bb['ci95'][1]:+.1f}]"])
table_stat = md_table(["FuzzCal versus", "Median Δ %", "Series won", "Holm p", "Effect r", "Mean Δ ×10³", "95 % CI"], stat_rows,
                      "Paired comparison of 2019 Winkler scores. Negative values favour FuzzCal. Wilcoxon "
                      f"signed-rank test over {N_SERIES} series (horizons and seeds averaged), Holm-corrected "
                      "over the 12 baselines (quantile regression is in the correction but omitted here). The "
                      "bootstrap resamples 168-hour blocks, weights all tasks equally and uses the first seed.")

abl = [("QT", "1 rule (no regimes)"), ("Fz-vol-only", "Error size only (3 rules)"),
       ("Fz-level-only", "Forecast level only (3 rules)"), ("LinQT", "Linear in the two inputs"),
       ("CrispQT", "Crisp 3 × 3 regimes"), ("Fz-2x2", "Fuzzy 2 × 2"), ("FuzzCal", "Fuzzy 3 × 3 (proposed)"),
       ("Fz-5x5", "Fuzzy 5 × 5"), ("Fz-gaussian", "Gaussian memberships"),
       ("Fz-symmetric", "Symmetric interval"), ("Fz-normalised", "Normalised scores")]
table_abl = md_table(["Variant", "Cov. %", "Width", "Winkler", "Held-out gap", "Regime gap"],
                     [[bold(m, n), pct(A.coverage[m]), f(A.width[m], 3), bold(m, f(A.winkler[m])),
                       pct(A.gap_heldout[m], 2), pct(A.gap_regime[m], 2)] for m, n in abl],
                     "Ablation on 2019 (first seed).")

rob_methods = ["SCP", "KernelCP", "ACI", "QT", "LinQT", "FuzzCal"]
scen = [("Clean (2019)", None, None), ("Noise on regime inputs, s.d. 1", "context_noise", 1.0),
        ("50 % of feedback lost", "missing_feedback", 0.5), ("80 % of feedback lost", "missing_feedback", 0.8),
        ("Error scale × 2 from July", "error_scale_shift", 2.0), ("1 month of initial residuals", "init_months", 1),
        ("Ridge base forecaster", "base_model", "ridge"), ("MLP base forecaster", "base_model", "mlp"),
        ("Nominal 95 %", "alpha", 0.05), ("Nominal 80 %", "alpha", 0.2)]
rob_rows = []
for label, sc, lv in scen:
    row = [label]
    for m in rob_methods:
        if sc is None:
            row.append(f"{pct(T.coverage[m])} / {f(T.winkler[m], 3)}")
        elif sc == "context_noise" and m not in ("KernelCP", "FuzzCal"):
            row.append("–")
        else:
            row.append(f"{pct(robm(sc, lv, m))} / {f(robm(sc, lv, m, 'winkler'), 3)}")
    rob_rows.append(row)
table_rob = md_table(["Scenario"] + ["Split CP", "Kernel", "ACI", "QT", "Linear", "FuzzCal"], rob_rows,
                     "Robustness: coverage % / Winkler score, averaged over all tasks. The nominal level is 90 % "
                     "unless stated. The clean row averages five seeds; other rows use the first seed. Scores at different nominal levels are not comparable with each other.")

eff_rows = [[NAMES[m], f(eff.us_per_interval[m], 1), int(eff.state_floats[m])]
            for m in ["RollingCP", "WeightedCP", "KernelCP", "ACI", "QT", "CQR-QT", "LinQT", "CrispQT",
                      "FuzzCal"]]
table_eff = md_table(["Method", "µs per interval", "Stored numbers"], eff_rows,
                     "Online cost of one two-sided interval (pure Python/NumPy, one CPU core; base forecaster "
                     "excluded).")

# ------------------------------------------------------------------ text
k_cp = paired("winkler", "test2019", "KernelCP")
k_qt = paired("winkler", "test2019", "QT")
k_lin = paired("winkler", "test2019", "LinQT")
k_cr = paired("winkler", "test2019", "CrispQT")
g_qt = paired("gap_heldout", "test2019", "QT")
g_lin = paired("gap_heldout", "test2019", "LinQT")

lin_sentence = ("the advantage over the linear tracker is small and "
                + ("not statistically significant" if k_lin["p_holm"] >= 0.05 else
                   "statistically detectable but practically minor")
                + f" (median {k_lin['median_diff']:+.2f} %, Holm p {pval(k_lin['p_holm'])})")

md = f"""---
title: "Fuzzy-Rule Online Calibration of Prediction Intervals for Load, Wind and Solar Forecasting: Benefits and Limits under Delayed Feedback"
author: "[Author Name(s)]^1^ — [Department, Institution, City, Country] — Corresponding author: [email]"
---

# Abstract {{-}}

Grid operators need forecast intervals whose stated coverage holds not only on average but also in the operating
conditions that matter. We study FuzzCal, a calibration layer in which the lower and upper interval offsets are the
outputs of a zero-order Takagi–Sugeno fuzzy system over two quantities known when the forecast is issued: the
forecast level and the recent error size. Rule consequents are learned online by pinball-loss gradient steps that
respect the delay with which observations arrive. The method is a fuzzy-basis instance of online quantile
regression; we state its rule-wise long-run coverage property under delayed feedback and test it on {N_SERIES} European
load, wind and solar series at 1 h and 24 h horizons ({N_TASKS} tasks). On 2019 data FuzzCal attains
{pct(T.coverage['FuzzCal'])} % coverage at a nominal 90 % and the lowest mean Winkler score ({f(T.winkler['FuzzCal'])}),
{abs(k_qt['median_diff']):.1f} % below a single-rule quantile tracker and {abs(k_cp['median_diff']):.1f} % below
context-kernel conformal prediction (median over series). A linear function of the same two inputs performs almost
as well ({f(T.winkler['LinQT'])}; no significant difference across series), so conditioning on these inputs, more than fuzziness itself, accounts for most of the
gain. Coverage during the largest 10 % of ramps remains poor ({pct(errcov('top10_realised_ramp', 1, 'FuzzCal'))} %). Each
interval costs about {eff.us_per_interval['FuzzCal']:.0f} µs and the calibrator stores {int(eff.state_floats['FuzzCal'])} numbers.

**Keywords:** probabilistic forecasting; conformal prediction; Takagi–Sugeno fuzzy system; renewable energy; smart
grid; distribution shift; online learning.

# 1. Introduction

Reserve sizing, unit commitment and storage scheduling depend on how uncertain a load or renewable forecast is, not
only on its expected value [1]. A useful prediction interval should cover the outcome with its stated probability and
be as narrow as possible; the Winkler (interval) score rewards exactly this combination [2]. Conformal methods turn
the residuals of any point forecaster into intervals, but their classical guarantee requires exchangeable data, which
autocorrelated and non-stationary energy series do not provide [6]. Online schemes such as adaptive conformal
inference (ACI) [4] and conformal PID control [5] restore long-run coverage by feeding past misses back into the
threshold.

Long-run coverage is a weak requirement. A method can cover 90 % of hours overall while covering almost all calm hours
and far fewer turbulent ones, which is when reserves are needed. In our data a single online threshold covers between
{pct(min(reg_cov['QT']))} % and {pct(max(reg_cov['QT']))} % across nine operating regimes defined by forecast level and recent
error size. Fuzzy sets [3] are a natural way to describe such regimes: their boundaries overlap, so a threshold can
vary smoothly, and each rule consequent can be read by an operator. Fuzzy prediction-interval models have been used for
microgrid forecasting [22]; here the fuzzy system instead calibrates an arbitrary forecaster online.

The contributions are deliberately modest and are as follows.

1. A calibrator in which asymmetric interval offsets are Takagi–Sugeno outputs [20] updated online under
   feedback delayed by the forecast horizon.
2. A short, explicit rule-wise coverage statement for this delayed setting (Proposition 1). It specialises known
   results on online quantile regression with features [16–18] and is not presented as new theory.
3. An evaluation on {N_SERIES} series and two horizons against calibration baselines, including a linear model with the
   same inputs and crisp regimes, with ablation, robustness, error and cost analyses and fully reproducible code.

We ask: **RQ1** does fuzzy-rule calibration improve the interval score over established calibrators? **RQ2** does it
reduce coverage differences between operating conditions? **RQ3** which design choices matter? **RQ4** does it remain
reliable under shift, missing feedback and other changes?

# 2. Related Work

**Online and weighted conformal prediction.** ACI adapts the miscoverage level after every error [4]; Zaffran et al.
aggregate several adaptation rates [9]; conformal PID control tracks the score quantile directly and adds integral
feedback [5]. Barber et al. weight calibration samples to limit the loss of coverage when exchangeability fails [6].
EnbPI builds time-series intervals from an ensemble without a held-out calibration split [8], and HopCPT reweights
past errors using learned similarity between time steps [10]. Conformalized quantile regression (CQR) calibrates
quantile forecasts [7].

**Energy applications.** Moradi et al. weight calibration history by similarity to the current forecasting condition
for renewable forecasts [11]. Gangwar et al. propose group-conditional asymmetric split conformal intervals for solar
and wind [13]. Suresh et al. apply ACI to hour-ahead photovoltaic forecasting [14]. Sanchela and Anand argue that ACI
calibrates globally but only weakly locally and modify its recursion [12].

**Conditional guarantees.** Exact conditional coverage is out of reach without assumptions, but coverage over a chosen
class of groups or features is attainable, both in batch [15, 17] and online [16, 18]. A fuzzy partition is one such
feature class: overlapping, non-negative and summing to one. This paper does not claim a new conformal principle. Its
question is practical: whether this interpretable feature class is worthwhile for energy forecasting compared with
simpler alternatives.

# 3. Proposed Method

## 3.1 Setting

Let $y_t$ be the normalised load or generation at hour $t$ and $\\hat y_t$ a point forecast issued at $t-h$ by any model.
The signed residual is $s_t = y_t-\\hat y_t$. An interval for $y_t$ must be issued at $t-h$, so only $s_i$ with
$i\\le t-h$ may be used. We target miscoverage $\\alpha=0.1$, split equally between the two tails, $a=\\alpha/2$.

## 3.2 Fuzzy regimes

Two inputs, both known at issue time, describe the operating condition: $z_{{1,t}}=\\hat y_t$ (forecast level) and
$z_{{2,t}}$, the mean absolute value of the latest 24 observed residuals with $i\\le t-h$ (recent error size). Each input has three triangular
sets (low, medium, high) with centres at the 10th, 50th and 90th percentiles of the initialisation year and shoulder
sets at the extremes, so memberships $A_j(z_1)$ and $B_k(z_2)$ each sum to one. The firing strength of rule $(j,k)$ is
the product

$$\\phi_{{jk,t}} = A_j(z_{{1,t}})\\,B_k(z_{{2,t}}), \\qquad \\sum_{{j=1}}^{{3}}\\sum_{{k=1}}^{{3}}\\phi_{{jk,t}} = 1 .$$

A rule reads: *if the forecast level is $j$ and the recent error is $k$, then the upper offset is $\\theta^{{\\mathrm{{up}}}}_{{jk}}$ and the
lower offset is $\\theta^{{\\mathrm{{lo}}}}_{{jk}}$.* The system output and interval are

$$q^{{\\mathrm{{up}}}}_t = \\sum_{{r=1}}^{{9}} \\theta^{{\\mathrm{{up}}}}_{{r}}\\,\\phi_{{r,t}}, \\qquad q^{{\\mathrm{{lo}}}}_t = \\sum_{{r=1}}^{{9}} \\theta^{{\\mathrm{{lo}}}}_{{r}}\\,\\phi_{{r,t}},$$

$$C_t = \\left[\\hat y_t - q^{{\\mathrm{{lo}}}}_t,\\; \\hat y_t + q^{{\\mathrm{{up}}}}_t\\right].$$

Crossed bounds are replaced by their midpoint and bounds are floored at zero; neither operation can remove a
non-negative observation from an interval.

![Structure of FuzzCal. The base forecaster is unchanged; only the nine consequents per tail are updated.]({FIG}/fig1_framework.png){{width=6.3in}}

## 3.3 Online learning of the consequents

When $y_i$ is observed, each tail is updated by a gradient step on the pinball loss [19] of the threshold that was
actually issued:

$$\\theta^{{\\mathrm{{up}}}} \\leftarrow \\theta^{{\\mathrm{{up}}}} + \\eta\\,(e_i - a)\\,\\phi_i ,$$

where the miss indicator $e_i$ equals 1 if $s_i$ exceeds $q^{{\\mathrm{{up}}}}_i$ and 0 otherwise. The lower tail is updated in the same way
with $-s_i$ and $q^{{\\mathrm{{lo}}}}_i$. A miss raises the consequents of the rules that fired, a hit
lowers them slightly. The step is $\\eta=\\eta_0\\sigma_0$, where $\\sigma_0$ is the standard deviation of the initialisation
residuals, so $\\eta_0$ is scale-free. All consequents start at the initialisation-year quantile.

**Procedure** (for each hour $t$): (i) for every newly observed $i\\le t-h$, update $\\theta^{{\\mathrm{{up}}}}$ and $\\theta^{{\\mathrm{{lo}}}}$; (ii) compute
$z_t$ and $\\phi_t$; (iii) output $C_t$. With 9 rules this is O(9) time and memory per hour.

## 3.4 Rule-wise coverage

**Proposition 1.** Suppose $-B \\le s_i \\le B$, $\\theta_1$ is the initial vector of one tail, $e_i$ the miss indicator and
updates $i=1,\\dots,T$ are applied, each threshold having been issued $h$ hours in advance. Then for every rule $r$

$$\\left|\\sum_{{i=1}}^{{T}}\\phi_{{i,r}}\\,(e_i-a)\\right| \\le \\frac{{\\lVert\\theta_1\\rVert+\\sqrt{{\\lVert\\theta_1\\rVert^2+T\\left(2\\eta B+(2h-1)\\eta^2\\right)}}}}{{\\eta}} .$$

*Proof.* Write $g_i=e_i-a$, so $g_i^2<1$ and $\\lVert\\phi_i\\rVert\\le 1$. Expanding the update,
$\\lVert\\theta_{{i+1}}\\rVert^2 = \\lVert\\theta_i\\rVert^2 + 2\\eta g_i\\,\\phi_i^\\top\\theta_i + \\eta^2 g_i^2\\lVert\\phi_i\\rVert^2$.
The issued threshold $q_i$ used a vector missing at most the last $h-1$ updates, so
$\\phi_i^\\top\\theta_i = q_i + \\delta_i$ where $\\delta_i$ is at most $(h-1)\\eta$ in absolute value. A miss implies $q_i<s_i\\le B$ and a hit implies
$q_i\\ge s_i\\ge -B$, hence $g_i q_i\\le B$ in both cases. Therefore
$\\lVert\\theta_{{i+1}}\\rVert^2\\le\\lVert\\theta_i\\rVert^2+2\\eta B+(2h-1)\\eta^2$. Summing over $i$ bounds
$\\lVert\\theta_{{T+1}}\\rVert$, and the claim follows from $\\theta_{{T+1}}-\\theta_1=\\eta\\sum_i g_i\\phi_i$. $\\square$

Consequently, if the total firing $W_r=\\sum_i\\phi_{{i,r}}$ of a rule grows linearly with $T$, its firing-weighted
miscoverage converges to $a$ at rate $O(T^{{-1/2}})$, with no distributional assumption. The bound is a worst-case,
asymptotic statement: with one or two years of hourly data it is too loose to certify coverage numerically, so the
regime coverage reported below is an empirical finding.

# 4. Experimental Setup

**Data.** Hourly actual load, wind and solar generation from Open Power System Data, version 2020-10-06 [24, 25].
Gaps of up to three hours are forward-filled; longer gaps are excluded from training and scoring. Each series is
divided by its 99.5th percentile over the training years. Solar series are scored only in hours whose training-period
climatological mean exceeds 1 % of that scale, so trivially covered night hours do not inflate coverage.

{table_data}

Each selected series is at least 99.7 % complete over 2015–2019. Forward-filled values (at most three consecutive
hours) are treated as observations.

**Temporal protocol.** 2015–2016 train the base forecasters; 2017 initialises calibrators and places the fuzzy sets;
2018 selects hyper-parameters; 2019 is the test year; January–September 2020 is an additional shifted period. No
in-sample residual is used for calibration.

**Base forecaster.** LightGBM [23] with lagged values, rolling statistics and calendar terms, using only data up to
$t-h$ and no weather forecasts. Ridge regression and a two-layer perceptron are used as alternatives in robustness
tests. Because no weather input is available, 24 h wind and solar forecasts are weak (Table 1) and their intervals
correspondingly wide; capacity growth also leaves a positive residual bias. The comparison isolates calibration, not
forecasting skill.

**Baselines.** Raw quantile regression; split, rolling-window and recency-weighted conformal prediction; a
context-kernel method that weights past scores by Gaussian similarity in $(z_1,z_2)$, motivated by [11] but not a
reproduction of it; ACI; the quantile tracker and its proportional–integral form [5] (without a scorecaster); a
tracker on error-size-normalised scores; CQR with a tracker; a linear tracker $q_t=\\theta^\\top[1,z_{{1,t}},z_{{2,t}}]$ whose inputs are standardised with initialisation-year statistics and
clipped to three standard deviations; and a crisp version of the nine regimes. ACI uses a window of {cfg['fixed']['aci_window']} scores and
the weighted and kernel methods {cfg['fixed']['window']}. All use the same forecasts, delays and tails. ACI levels outside (0, 1) are clipped
to the largest or smallest stored score.

**Tuning.** Each calibrator receives one global hyper-parameter, chosen from a grid of 7 to 9 values by the mean 2018
Winkler score relative to split CP (split CP has none). FuzzCal selected $\\eta_0={par['all_tasks']['FuzzCal']}$.

**Metrics and tests.** Coverage, mean width and the Winkler score $W_\\alpha=(u-l)+\\frac{{2}}{{\\alpha}}\\max(l-y,0)
+\\frac{{2}}{{\\alpha}}\\max(y-u,0)$ [2]. The *held-out gap* is the count-weighted absolute deviation from 90 % coverage over
groups that no calibrator uses (hour of day, month, quintile of forecast ramp), averaged over the three. The *regime
gap* is the same over the nine crisp regimes; it favours methods built on $(z_1,z_2)$ and is reported for
completeness. *Local error* is the mean absolute deviation of 168 h rolling coverage. The LightGBM experiments use
five seeds. The primary metric is the 2019 Winkler score; the others are secondary. Differences are tested with the
Wilcoxon signed-rank test over series [21], Holm-corrected across methods within each metric, and with a
moving-block bootstrap over time.

# 5. Results

## 5.1 Overall performance (RQ1)

{main_table(T, "Test year 2019, mean over 46 tasks and five seeds. Width and Winkler are in normalised units; coverage gaps and local error are in percentage points; nominal coverage is 90 %.")}

FuzzCal has the lowest mean Winkler score among all methods in Table 2. The best baseline is the
{NAMES[best_other].lower()} ({f(T.winkler[best_other])}), and the best baseline that does not use the
two regime inputs is {NAMES[best_nonreg]} ({f(T.winkler[best_nonreg])}, {abs(rel(T.winkler['FuzzCal'], T.winkler[best_nonreg])):.1f} % higher
than FuzzCal). Uncalibrated quantile regression covers only {pct(T.coverage['QR'])} % and split CP {pct(T.coverage['SCP'])} %.
Online methods are all close to 90 %. Kernel and window methods under-cover slightly
({pct(T.coverage['KernelCP'])} % for the kernel method), which partly explains their narrower intervals. The integral term
changes the tracker's results very little at the selected step size.

{table_stat}

Across series the improvement over the single-rule tracker (median {k_qt['median_diff']:+.2f} %, {k_qt['wins']}/{k_qt['n_series']} series),
the kernel method ({k_cp['median_diff']:+.2f} %) and crisp regimes ({k_cr['median_diff']:+.2f} %) is consistent (Table 3).
However, {lin_sentence}. Over the individual tasks FuzzCal beats the linear tracker in {wins['LinQT']} of {N_TASKS}.
A practitioner who does not need interval-valued rules would lose little by using the linear form.

{table_kind}

![Winkler score of each calibrator relative to split conformal prediction, 2019.]({FIG}/fig2_relative_winkler.png){{width=6.3in}}

The ranking depends on the data type (Table 4). For load, where the base forecaster is accurate, all methods are close:
FuzzCal {f(kinds['FuzzCal', 'load'])} against {f(kinds['LinQT', 'load'])} for the linear tracker. The linear tracker is
{'better' if kinds['LinQT', 'wind'] < kinds['FuzzCal', 'wind'] else 'worse'} than FuzzCal on wind
({f(kinds['LinQT', 'wind'])} against {f(kinds['FuzzCal', 'wind'])}), while FuzzCal is
{'better' if kinds['FuzzCal', 'solar'] < kinds['LinQT', 'solar'] else 'worse'} on solar
({f(kinds['FuzzCal', 'solar'])} against {f(kinds['LinQT', 'solar'])}).

## 5.2 Coverage across conditions (RQ2)

The held-out gap falls from {pct(T.gap_heldout['QT'], 2)} points for the single-rule tracker to
{pct(T.gap_heldout['FuzzCal'], 2)} for FuzzCal (Holm p {pval(g_qt['p_holm'])} across series). Against the linear tracker
({pct(T.gap_heldout['LinQT'], 2)} points) the difference is small but consistent ({g_lin['wins']} of {g_lin['n_series']}
series, Holm p {pval(g_lin['p_holm'])}). Across the nine regimes,
pooled over tasks, coverage ranges from {pct(min(reg_cov['FuzzCal']))} % to {pct(max(reg_cov['FuzzCal']))} % for FuzzCal,
{pct(min(reg_cov['LinQT']))} % to {pct(max(reg_cov['LinQT']))} % for the linear tracker, {pct(min(reg_cov['QT']))} % to
{pct(max(reg_cov['QT']))} % for the single-rule tracker and {pct(min(reg_cov['SCP']))} % to {pct(max(reg_cov['SCP']))} % for split CP.
The regimes are built from FuzzCal's own inputs, so this measures whether the method achieves what it is designed to
achieve rather than conditional coverage in general.

![Example for German wind, 24 h ahead: two weeks of intervals (top) and 30-day rolling coverage over 2019–2020 (bottom).]({FIG}/fig4_example.png){{width=6.3in}}

# 6. Ablation (RQ3)

{table_abl}

Table 5 shows that the forecast level is the more informative input: level alone scores {f(A.winkler['Fz-level-only'])},
error size alone {f(A.winkler['Fz-vol-only'])}, and both together {f(A.winkler['FuzzCal'])}. Overlapping sets improve on crisp
regimes ({f(A.winkler['CrispQT'])}) with the same number of parameters. Asymmetric tails matter
(symmetric: {f(A.winkler['Fz-symmetric'])}). The partition size and membership shape have small effects (2 × 2:
{f(A.winkler['Fz-2x2'])}; 5 × 5: {f(A.winkler['Fz-5x5'])}; Gaussian: {f(A.winkler['Fz-gaussian'])}). Normalising scores by recent error
size, which feeds the same information in twice, does not help the interval score ({f(A.winkler['Fz-normalised'])}),
although it lowers the held-out gap slightly ({pct(A.gap_heldout['Fz-normalised'], 2)} against
{pct(A.gap_heldout['FuzzCal'], 2)} points). Every variant differs from the proposed one in Winkler score across
series (Holm p ≤ {max(o['p_holm'] for o in stat['paired_across_series'] if o['family'] == 'ablation' and o['metric'] == 'winkler' and o['period'] == 'test2019'):.3f}).

**Is the gain only bias correction?** The base forecasts for wind and solar are biased, so a simpler explanation
would be that asymmetric online offsets merely remove this bias. We therefore shifted each forecast by the mean of
its recent residuals (window and step size chosen on 2018 from 24, 168 and 720 h) before calibrating. A single
tracker on corrected forecasts scores {f(bc['BC-QT'])}, no better than without correction ({f(A.winkler['QT'])}), and
FuzzCal without correction beats it on {bc_wins('BC-QT')} of {N_TASKS} tasks. Correction also worsens FuzzCal ({f(bc['BC-FuzzCal'])}).
Rolling bias correction does not explain the result.

**Would per-series tuning change the ranking?** One global step size might penalise the simpler trackers. Choosing
$\\eta_0$ separately for every task on 2018 gives 2019 Winkler scores of {f(PS['QT'].mean())} (single rule),
{f(PS['CrispQT'].mean())} (crisp), {f(PS['LinQT'].mean())} (linear) and {f(PS['FuzzCal'].mean())} (FuzzCal). The single-rule tracker
gains most, but FuzzCal remains better than it (median {ps_test('QT')[0]:+.1f} % over series, {ps_test('QT')[1]} of {N_SERIES},
uncorrected p {pval(ps_test('QT')[2])}); against the linear tracker the median difference is {ps_test('LinQT')[0]:+.1f} %
(uncorrected p {pval(ps_test('LinQT')[2])}).

**Step-size sensitivity.** We swept $\\eta_0$ from {sens.index.get_level_values('eta').min():g} to {sens.index.get_level_values('eta').max():g} on the test year, as a diagnostic only.
FuzzCal stays within 2 % of its best score for $\\eta_0$ between {good_range('FuzzCal')[0]:g} and {good_range('FuzzCal')[1]:g}, the linear
tracker between {good_range('LinQT')[0]:g} and {good_range('LinQT')[1]:g}, and the single-rule tracker between {good_range('QT')[0]:g} and
{good_range('QT')[1]:g}. FuzzCal therefore offers no advantage in step-size tolerance; the methods merely have different
optimal ranges, and each needs its step size chosen on held-out data.

![Ablation results on 2019.]({FIG}/fig5_ablation.png){{width=6.3in}}

The learned consequents can be inspected directly. For German day-ahead wind (Figure 5) they show how the upper and
lower offsets differ across the nine rules, which a single threshold cannot express; their large size reflects the
weak day-ahead base forecast. They are online estimates at one instant, not fixed physical constants.

![Rule consequents at the end of 2019 for German wind, 24 h ahead (normalised units).]({FIG}/fig7_rules.png){{width=5.0in}}

# 7. Robustness and Generalisation (RQ4)

**Natural shift.** In 2020, which includes the pandemic period, split CP falls to {pct(S.coverage['SCP'])} % coverage while
FuzzCal keeps {pct(S.coverage['FuzzCal'])} % and has the lowest mean Winkler score ({f(S.winkler['FuzzCal'])}; linear
tracker {f(S.winkler['LinQT'])}; kernel {f(S.winkler['KernelCP'])}), although across series it is not significantly better
than the linear tracker (Holm p {pval(paired('winkler', 'shift2020', 'LinQT')['p_holm'])}) or the kernel method (Holm p {pval(paired('winkler', 'shift2020', 'KernelCP')['p_holm'])}). No setting was changed for 2020. The data cannot separate
the effect of the pandemic from capacity growth.

{table_rob}

**Missing feedback and input noise.** With half of the observations withheld from the calibrator, FuzzCal's coverage
is {pct(robm('missing_feedback', 0.5, 'FuzzCal'))} %, and {pct(robm('missing_feedback', 0.8, 'FuzzCal'))} % with 80 % withheld. Adding noise
of one standard deviation to the regime inputs raises its Winkler score from {f(T.winkler['FuzzCal'], 3)} to
{f(robm('context_noise', 1.0, 'FuzzCal', 'winkler'), 3)}; coverage stays at {pct(robm('context_noise', 1.0, 'FuzzCal'))} %.

**Abrupt change.** This is where the fuzzy partition costs something. When forecast errors are doubled from July
2019, with the base forecasts unchanged (scored July–December), FuzzCal covers {pct(robm('error_scale_shift', 2.0, 'FuzzCal'))} %,
below the single-rule tracker ({pct(robm('error_scale_shift', 2.0, 'QT'))} %), the linear tracker
({pct(robm('error_scale_shift', 2.0, 'LinQT'))} %) and ACI ({pct(robm('error_scale_shift', 2.0, 'ACI'))} %), though far above split CP
({pct(robm('error_scale_shift', 2.0, 'SCP'))} %). Splitting updates over nine rules slows each rule's adaptation. Its Winkler
score ({f(robm('error_scale_shift', 2.0, 'FuzzCal', 'winkler'), 3)}) stays level with the linear tracker
({f(robm('error_scale_shift', 2.0, 'LinQT', 'winkler'), 3)}). When the calibrator starts from only one month of residuals (fuzzy
sets unchanged) it covers {pct(robm('init_months', 1, 'FuzzCal'))} %. FuzzCal is also not the best everywhere: with 80 % of
feedback lost the kernel method scores better ({f(robm('missing_feedback', 0.8, 'KernelCP', 'winkler'), 3)} against
{f(robm('missing_feedback', 0.8, 'FuzzCal', 'winkler'), 3)}), and with the perceptron forecaster or at a nominal 80 % the linear tracker does.

**Other forecasters and settings.** The method needs only residuals. With ridge and perceptron forecasters its Winkler
scores are {f(robm('base_model', 'ridge', 'FuzzCal', 'winkler'), 3)} and {f(robm('base_model', 'mlp', 'FuzzCal', 'winkler'), 3)}, against
{f(robm('base_model', 'ridge', 'QT', 'winkler'), 3)} and {f(robm('base_model', 'mlp', 'QT', 'winkler'), 3)} for the single-rule tracker.
Selecting hyper-parameters on the load series alone returns the same step size for FuzzCal, the linear and the
single-rule tracker as selecting on all series, so their results on wind and solar do not depend on having seen
those data types during tuning.

![Coverage under lost feedback, noisy regime inputs and an abrupt change of error scale.]({FIG}/fig6_robustness.png){{width=6.3in}}

# 8. Computational Cost

{table_eff}

FuzzCal takes about {eff.us_per_interval['FuzzCal']:.0f} µs per interval against {eff.us_per_interval['QT']:.0f} µs for a scalar tracker, and far less
than methods that re-weight a calibration window at every step (Table 7). Seed-to-seed variation from the base forecaster is small: the standard deviation of the mean
FuzzCal Winkler score over five seeds is
{res[(res.method == 'FuzzCal') & (res.period == 'test2019')].groupby('seed').winkler.mean().std():.5f}.

# 9. Error Analysis

The main failure mode is sudden change. In the 10 % of hours with the largest realised change over the horizon,
coverage is {pct(errcov('top10_realised_ramp', 1, 'FuzzCal'))} % for FuzzCal, {pct(errcov('top10_realised_ramp', 1, 'LinQT'))} % for the linear
tracker, {pct(errcov('top10_realised_ramp', 1, 'QT'))} % for the single-rule tracker and {pct(errcov('top10_realised_ramp', 1, 'SCP'))} % for split
CP. It is lowest for 1 h wind ({pct(errcov('top10_realised_ramp', 1, 'FuzzCal', kind='wind', h=1))} %) and 24 h solar
({pct(errcov('top10_realised_ramp', 1, 'FuzzCal', kind='solar', h=24))} %). Forecast level and past error size carry little warning of an
imminent ramp; this analysis conditions on the outcome and is diagnostic only. Numerical weather prediction inputs, as
regime variables as well as forecaster features, are the obvious remedy. Coverage also varies by hour of day, from
{pct(min(errcov('hour', i, 'FuzzCal') for i in range(24)))} % to {pct(max(errcov('hour', i, 'FuzzCal') for i in range(24)))} %, because time of day is
not among the regime inputs.

# 10. Discussion and Limitations

The answers to the research questions are: RQ1, yes against single-threshold, window and kernel calibrators, but not
significantly against a linear model of the same inputs; RQ2, yes relative to a single threshold; RQ3, the forecast level
and asymmetric tails matter most, overlap helps over crisp regimes, and partition details matter little; RQ4,
coverage stays near nominal under lost feedback, noisy inputs and short histories, but falls below the simpler
trackers after an abrupt change of error scale and drops sharply during the largest ramps.

Relative to the linear form, the practical value of the fuzzy form lies in more even coverage across regimes and nine
readable rules per tail, not in a better interval score. These results do not show a general superiority of fuzzy
systems.

Limitations: (i) no weather forecasts, so day-ahead renewable accuracy is far from operational practice; (ii) national
aggregates from one European data source, so plant- or feeder-level behaviour is untested; (iii) some neighbouring
series share weather, so tests over series may overstate independent evidence, which is why a time-block bootstrap is
also reported; (iv) HopCPT [10], aggregated ACI [9], scorecasting and deep probabilistic forecasters were not
evaluated; (v) Proposition 1 is asymptotic; (vi) only two regime inputs were studied; a grid partition grows as $3^d$ with $d$ inputs, so more inputs would need a
sparser rule base, and regimes defined by fixed
percentiles may drift as capacity grows.

# 11. Conclusion

A nine-rule Takagi–Sugeno calibrator, updated online with properly delayed feedback, gave the lowest mean interval
score among the calibrators tested on {N_SERIES} load, wind and solar series (statistically tied with a linear
model of the same inputs) and made coverage far more even across
operating regimes than a single threshold, at negligible cost. The linear model adapted better to an abrupt change, and
neither anticipated large ramps. Future work should add weather-forecast regime variables, adapt the fuzzy sets online
and test decision value in reserve scheduling.

# Declarations {{-}}

**Data availability.** The data are public [25]. Code, configuration and result files are available at
https://github.com/Bhargavteja-9779/c_d_1.

**Use of generative AI.** An AI assistant (Claude, Anthropic) was used to help design the study, write and run the
code, and draft the manuscript. The authors must verify the content and take responsibility for it.
*[Authors: confirm or revise this statement according to the publisher's policy before submission.]*

**Competing interests.** *[To be completed by the authors.]* **Funding.** *[To be completed by the authors.]*

# References {{-}}

[1] T. Hong, S. Fan, "Probabilistic electric load forecasting: A tutorial review," *Int. J. Forecast.*, vol. 32, no. 3, pp. 914–938, 2016. doi:10.1016/j.ijforecast.2015.11.011

[2] T. Gneiting, A.E. Raftery, "Strictly proper scoring rules, prediction, and estimation," *J. Am. Stat. Assoc.*, vol. 102, no. 477, pp. 359–378, 2007. doi:10.1198/016214506000001437

[3] L.A. Zadeh, "Fuzzy sets," *Inf. Control*, vol. 8, no. 3, pp. 338–353, 1965. doi:10.1016/S0019-9958(65)90241-X

[4] I. Gibbs, E. Candès, "Adaptive conformal inference under distribution shift," in *Advances in Neural Information Processing Systems 34*, 2021. arXiv:2106.00170

[5] A.N. Angelopoulos, E.J. Candès, R.J. Tibshirani, "Conformal PID control for time series prediction," in *Advances in Neural Information Processing Systems 36*, 2023. arXiv:2307.16895

[6] R.F. Barber, E.J. Candès, A. Ramdas, R.J. Tibshirani, "Conformal prediction beyond exchangeability," *Ann. Stat.*, vol. 51, no. 2, pp. 816–845, 2023. doi:10.1214/23-AOS2276

[7] Y. Romano, E. Patterson, E.J. Candès, "Conformalized quantile regression," in *Advances in Neural Information Processing Systems 32*, 2019. arXiv:1905.03222

[8] C. Xu, Y. Xie, "Conformal prediction for time series," arXiv:2010.09107, 2020.

[9] M. Zaffran, A. Dieuleveut, O. Féron, Y. Goude, J. Josse, "Adaptive conformal predictions for time series," arXiv:2202.07282, 2022.

[10] A. Auer, M. Gauch, D. Klotz, S. Hochreiter, "Conformal prediction for time series with modern Hopfield networks," in *Advances in Neural Information Processing Systems 36*, 2023. arXiv:2303.12783

[11] A. Moradi, M. Tanneau, R. Zandehshahvar, P. Van Hentenryck, "Enhanced renewable energy forecasting using context-aware conformal prediction," arXiv:2510.15780, 2025.

[12] M. Sanchela, P. Anand, "Local matters: Calibration requirements in online conformal forecasting," arXiv:2611.37953, 2026.

[13] S. Gangwar, A. Bains, B. Brahma, "Climate-invariant conformal prediction intervals for multi-horizon solar and wind forecasting," arXiv:2607.11470, 2026.

[14] V. Suresh, B.S. Revathi, J.M. Guerrero, "A non-parametric adaptive conformal inference based probabilistic hour-ahead solar PV power forecasting method," *Sci. Rep.*, vol. 16, art. 11730, 2026. doi:10.1038/s41598-026-40911-x

[15] C. Jung, G. Noarov, R. Ramalingam, A. Roth, "Batch multivalid conformal prediction," arXiv:2209.15145, 2022.

[16] O. Bastani, V. Gupta, C. Jung, G. Noarov, R. Ramalingam, A. Roth, "Practical adversarial multivalid conformal prediction," arXiv:2206.01067, 2022.

[17] I. Gibbs, J.J. Cherian, E.J. Candès, "Conformal prediction with conditional guarantees," *J. R. Stat. Soc. Ser. B*, vol. 87, no. 4, pp. 1100–1126, 2025. doi:10.1093/jrsssb/qkaf008

[18] A.N. Angelopoulos, M.I. Jordan, R.J. Tibshirani, "Gradient equilibrium in online learning: Theory and applications," arXiv:2501.08330, 2025.

[19] R. Koenker, G. Bassett, "Regression quantiles," *Econometrica*, vol. 46, no. 1, pp. 33–50, 1978. doi:10.2307/1913643

[20] T. Takagi, M. Sugeno, "Fuzzy identification of systems and its applications to modeling and control," *IEEE Trans. Syst. Man Cybern.*, vol. SMC-15, no. 1, pp. 116–132, 1985. doi:10.1109/TSMC.1985.6313399

[21] F. Wilcoxon, "Individual comparisons by ranking methods," *Biometrics Bull.*, vol. 1, no. 6, pp. 80–83, 1945.

[22] D. Sáez, F. Ávila, D. Olivares, C. Cañizares, L. Marín, "Fuzzy prediction interval models for forecasting renewable resources and loads in microgrids," *IEEE Trans. Smart Grid*, vol. 6, no. 2, pp. 548–556, 2015. doi:10.1109/TSG.2014.2377178

[23] G. Ke, Q. Meng, T. Finley, T. Wang, W. Chen, W. Ma, Q. Ye, T.-Y. Liu, "LightGBM: A highly efficient gradient boosting decision tree," in *Advances in Neural Information Processing Systems 30*, 2017, pp. 3146–3154.

[24] F. Wiese *et al.*, "Open Power System Data – Frictionless data for electricity system modelling," *Appl. Energy*, vol. 236, pp. 401–409, 2019. doi:10.1016/j.apenergy.2018.11.097

[25] Open Power System Data, "Data package Time series," version 2020-10-06, 2020. doi:10.25832/time_series/2020-10-06
"""


def finalise_references(text):
    """Number references in order of first citation and check that every one is cited."""
    import re
    body, refs = text.split("# References {-}")
    entries = {}
    for block in refs.strip().split("\n\n"):
        m = re.match(r"\[(\d+)\] (.*)", block, re.S)
        entries[m.group(1)] = m.group(2)
    order = []
    pat = re.compile(r"\[(\d+(?:\s*[,–-]\s*\d+)*)\](?!\()")

    def expand(s):
        nums = []
        for part in s.split(","):
            if "–" in part or "-" in part:
                a, b = map(int, re.split(r"[–-]", part))
                nums += range(a, b + 1)
            else:
                nums.append(int(part))
        return [str(n) for n in nums]

    def visit(m):
        out = []
        for n in expand(m.group(1)):
            if n not in entries:
                raise ValueError(f"citation {n} has no reference")
            if n not in order:
                order.append(n)
            out.append(order.index(n) + 1)
        return "[" + ", ".join(map(str, sorted(out))) + "]"

    body = pat.sub(visit, body)
    uncited = set(entries) - set(order)
    if uncited:
        print("dropping uncited references:", sorted(uncited, key=int))
    listing = "\n\n".join(f"[{i + 1}] {entries[n]}" for i, n in enumerate(order))
    return body + "# References {-}\n\n" + listing + "\n"


def caption_numbers(text):
    """Prefix table and figure captions with their running numbers."""
    import re
    n = {"t": 0, "f": 0}

    def tab(m):
        n["t"] += 1
        return f"Table: **Table {n['t']}.** "

    def fig(m):
        n["f"] += 1
        return f"![**Figure {n['f']}.** "

    text = re.sub(r"^Table: ", tab, text, flags=re.M)
    return re.sub(r"^!\[", fig, text, flags=re.M)


def main():
    os.makedirs(OUT, exist_ok=True)
    text = finalise_references(caption_numbers(md))
    src = os.path.join(OUT, "manuscript_source.md")
    open(src, "w").write(text)
    ref = os.path.join(OUT, "_reference.docx")
    docx_style.reference(ref)
    docx = os.path.join(OUT, "FuzzCal_SAGAR2027_Manuscript.docx")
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
