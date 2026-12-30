"""Build the v3 manuscript (DOCX, then PDF). Every reported result is read from ../results."""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pypandoc
from docx import Document
from docx.shared import Pt
from docx.text.paragraph import Paragraph
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import docx_style                                                                   # noqa: E402
import build_manuscript_v2 as v2                                                    # noqa: E402
from build_manuscript import caption_numbers, finalise_references, md_table         # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES3 = os.path.join(ROOT, "results", "v3")
FIG3 = os.path.join(ROOT, "figures", "v3")
OUT = os.path.join(ROOT, "manuscript", "v3")

S = json.load(open(os.path.join(RES3, "statistics_v3.json")))
SEL = json.load(open(os.path.join(RES3, "selected_v3.json")))
dev = pd.read_csv(os.path.join(RES3, "development_2018.csv"))
us = pd.read_csv(os.path.join(RES3, "us_raw.csv"))
gef = pd.read_csv(os.path.join(RES3, "gef_raw.csv"))
ridge = pd.read_csv(os.path.join(RES3, "us_ridge.csv"))
useries = pd.read_csv(os.path.join(RES3, "us_series.csv"))
timing = json.load(open(os.path.join(RES3, "timing.json")))
for t in (us, gef, ridge):
    t["gap_hm"] = (t.gap_hour + t.gap_month) / 2

pct, f, pcell = v2.pct, v2.f, v2.pcell
ST, PR = "TSK-agg", "v3"
UC = useries[useries.included].kind.value_counts().to_dict()
N_US, N_EU = int(useries.included.sum()), v2.N_CONF
N_AU = gef.series.nunique()
assert SEL == {"inputs": "change_ramp", "eta_c": 0.05, "n_series": 55}
assert S["v2_replicated"] and S["v3_more_even"] and S["v3_more_accurate"], "text must be rewritten"
prim = {r["id"]: r for r in S["primary_us"]}
later = {r["b"]: r for r in S["replication_later"]}


def sec(b, metric="winkler", period="test"):
    return next(r for r in S["secondary_us"] if (r["b"], r["metric"], r["period"]) == (b, metric, period))


def um(period="test", df=us):
    return df[df.period == period].groupby("method")[["coverage", "width", "winkler", "gap_regime", "gap_hm",
                                                      "ramp_coverage"]].mean()


U, UL, UD = um(), um("later"), um("doubled")


def med(df, a, b, col="winkler", period="test"):
    t = df[df.period == period].groupby(["method", "series"])[col].mean()
    x, y = t[a], t[b]
    d = x / y - 1 if col == "winkler" else x - y
    return float(np.median(d) * 100), int((x < y).sum()), len(x), float(stats.wilcoxon(x - y).pvalue)


def mw(v):
    m, w, n = v[0], v[1], v[2]
    return f"{m:+.2f} ({w}/{n})"


solar_med = {m: med(us[us.kind == "solar"], PR, m)[0] for m in (ST, "v3-linear-base")}
wind_med_st = med(us[us.kind == "wind"], PR, ST)[0]
load_med_st = med(us[us.kind == "load"], PR, ST)[0]
base_us = us[(us.period == "test") & (us.method == PR)].groupby(["kind", "h"]).base_nmae.mean()

# statements made in the text, checked against the data
assert prim["N1"]["ci95"][1] > 0 and prim["N1"]["wins"] < 0.65 * N_US
assert U.winkler["v3-inputs-only"] < U.winkler[PR] < U.winkler[ST]
assert UD.winkler[PR] > UD.winkler[ST]
assert U.ramp_coverage[PR] < U.ramp_coverage[ST] and solar_med[ST] < 0 < wind_med_st
assert sec("FuzzCal", "gap_hm")["median"] < 0 and sec(ST, "gap_hm")["median"] < 0

dg = gef[(gef.h == 24) & (gef.period == "test")].groupby(["method", "weather", "series"]).ramp_coverage.mean()
RAMP_GAIN = {m: float(np.median(dg.loc[(m, 1)] - dg.loc[(m, 0)]) * 100)
             for m in ("ACI", "QT", "FuzzCal", "Betting", ST, PR)}
RAMP_VS = {w: (float(np.median(dg.loc[(PR, w)] - dg.loc[(ST, w)]) * 100), int((dg.loc[(PR, w)] < dg.loc[(ST, w)]).sum()))
           for w in (0, 1)}
al_us, al_us_later = med(us, ST, "AggLin"), med(us, ST, "AggLin", period="later")
gap_sf = us[us.period == "test"].groupby(["method", "series"]).gap_regime.mean()
EVEN_ST = int((gap_sf[ST] < gap_sf["FuzzCal"]).sum())
EVEN_PR = int((gap_sf[PR] < gap_sf["FuzzCal"]).sum())
assert al_us[0] < 0 and al_us[3] < 0.05 and RAMP_VS[0][0] < 0 and RAMP_VS[1][0] < 0 and U.gap_regime[ST] > U.gap_regime["FuzzCal"]

# ------------------------------------------------------------------ tables
design_rows = [["Development (design only)", f"{v2.N_DEV} Europe, later {SEL['n_series']}", "to 2018", "–"],
               ["Europe, unused series", f"{N_EU}", "2019; 2020", "self-tuning calibrator"],
               ["United States (EIA-930)", f"{N_US}", "2023; 2024", "self-tuning and final method"],
               ["Australia (GEFCom2014)", f"{N_AU} sites", "2013–14", "weather inputs, final method"]]
table_design = md_table(["Collection", "Series", "Test period", "What it tests"], design_rows,
                        "Data collections. Each test was run with all settings frozen and success criteria already "
                        "committed.")

rep_rows = []
for m, label in (("FuzzCal", "Fixed-step fuzzy (GCACI [32])"), ("AggQT", "Aggregated tracker"),
                 ("Betting", "Parameter-free betting")):
    us_t = next(r for r in S["primary_us"] if r["b"] == m and r["a"] == ST)
    e1, e2 = v2.cmp(m), v2.cmp(m, "shift2020")
    rep_rows.append([label, f"{us_t['median']:+.2f} ({us_t['wins']}/{N_US})",
                     f"{later[m]['median']:+.2f} ({later[m]['wins']}/{N_US})",
                     f"{e1['median_rel_percent']:+.2f} ({e1['wins']}/{N_EU})",
                     f"{e2['median_rel_percent']:+.2f} ({e2['wins']}/{N_EU})"])
table_rep = md_table(["Self-tuning fuzzy versus", "US 2023", "US 2024", "Europe 2019", "Europe 2020"], rep_rows,
                     "Median per-series change in Winkler score, % (series won). Negative favours the self-tuning "
                     "calibrator. The 2023 US and 2019 European columns are pre-specified; all their Holm-corrected "
                     "p-values are below 0.001.")

NAMES = {"SCP": "Split CP", "KernelCP": "Context-kernel CP", "ACI": "ACI [4]", "QT": "Quantile tracker [5]",
         "LinQT": "Linear tracker [18]", "FuzzCal": "Fixed-step fuzzy (GCACI [32])",
         "AggQT": "Aggregated tracker", "AggLin": "Aggregated linear", "Betting": "Betting [29]",
         ST: "Self-tuning fuzzy", PR: "**Proposed (inputs + correction)**"}
order = ["SCP", "KernelCP", "ACI", "QT", "LinQT", "AggQT", "AggLin", "Betting", "FuzzCal", ST, PR]
table_us = md_table(["Method", "Cov. %", "Width", "Winkler", "Regime gap", "Hour–month gap", "Ramp cov. %"],
                    [[NAMES[m], pct(U.coverage[m]), f(U.width[m], 3), f(U.winkler[m]), pct(U.gap_regime[m], 2),
                      pct(U.gap_hm[m], 2), pct(U.ramp_coverage[m])] for m in order],
                    f"US test, 2023: means over {2 * N_US} tasks ({UC['load']} load, {UC['wind']} wind and "
                    f"{UC['solar']} solar series at 1 h and 24 h). Nominal coverage 90 %. Gaps in points.")

abl = [(ST, "no", "no", "fuzzy"), ("v3-inputs-only", "yes", "no", "fuzzy"),
       ("v3-correction-only", "no", "yes", "fuzzy"), ("v3-linear-base", "yes", "yes", "linear"),
       (PR, "yes", "yes", "fuzzy")]
table_abl3 = md_table(["Base", "Change inputs", "Correction", "Winkler", "Regime gap", "Hour–month gap",
                       "Ramp cov. %", "Proposed vs. row %"],
                      [[b, i, c, f(U.winkler[m]), pct(U.gap_regime[m], 2), pct(U.gap_hm[m], 2),
                        pct(U.ramp_coverage[m]),
                        "–" if m == PR else mw(med(us, PR, m))] for m, i, c, b in abl],
                      "Effect of the two additions on the US test (2023). Base “linear” has no rules; its "
                      "correction layer still uses them.")

day = gef[gef.method == PR].groupby(["kind", "h", "weather"])[["winkler", "coverage", "ramp_coverage"]].mean()
wrows = []
for kind in ("wind", "solar"):
    for h in (1, 24):
        a, b = day.loc[(kind, h, 0)], day.loc[(kind, h, 1)]
        wrows.append([kind.capitalize(), h, f(a.winkler, 3), f(b.winkler, 3), pct(a.ramp_coverage),
                      pct(b.ramp_coverage), pct(a.coverage), pct(b.coverage)])
table_weather = md_table(["Type", "h", "Score, none", "Score, weather", "Ramp cov., none", "Ramp cov., weather",
                          "Cov., none", "Cov., weather"], wrows,
                         "Australian sites: the proposed method with and without weather forecasts in the base "
                         "forecaster.")
wx = {r["metric"]: r for r in S["weather_gef"]}

res_us = pd.DataFrame(S["reserve_us"]).pivot(index="method", columns="ratio", values="mw") / 1000
res_eu = pd.DataFrame(S["reserve_europe"]).pivot(index="method", columns="ratio", values="mw") / 1000
RM = [("SCP", "Split CP"), ("ACI", "ACI"), ("QT", "Quantile tracker"), ("FuzzCal", "Fixed-step fuzzy"),
      ("Betting", "Betting"), (ST, "Self-tuning fuzzy"), (PR, "Proposed")]
ratios = list(res_us.columns)
table_reserve = md_table(["Method (US 2023)"] + [f"R = {r}" for r in ratios],
                         [[n] + [f(res_us.loc[m, r], 1) for r in ratios] for m, n in RM],
                         "Reserve-equivalent cost in GW, summed over the US series: mean interval width plus R times "
                         "the mean amount by which outcomes fall outside. R = 20 corresponds to the Winkler score.")


def save_pct(table, ratio, base_method, method):
    return 100 * (1 - table.loc[method, ratio] / table.loc[base_method, ratio])


ridge_u = ridge[ridge.period == "test"]
ridge_rows = [[label, mw(med(ridge, a, b))] for label, a, b in
              (("Self-tuning vs. fixed-step fuzzy", ST, "FuzzCal"), ("Self-tuning vs. betting", ST, "Betting"),
               ("Proposed vs. self-tuning", PR, ST), ("Proposed vs. ACI", PR, "ACI"))]
for label, col in (("Regime gap, proposed vs. self-tuning (points)", "gap_regime"),
                   ("Hour–month gap, proposed vs. self-tuning (points)", "gap_hm")):
    t = ridge_u.groupby(["method", "series"])[col].mean()
    ridge_rows.append([label, f"{np.median(t[PR] - t[ST]) * 100:+.2f} ({int((t[PR] < t[ST]).sum())}/{N_US})"])
ridge_score = med(ridge, PR, ST)
assert ridge_score[3] > 0.05, "text must be rewritten"
table_ridge = md_table(["Comparison, ridge base forecaster", "Median Δ (won)"], ridge_rows,
                       "US 2023 repeated with ridge regression as the base forecaster (not pre-specified). Score changes are in "
                       "percent.")
base_ridge = ridge_u[ridge_u.method == PR].groupby("kind").base_nmae.mean()
base_lgbm = us[(us.period == "test") & (us.method == PR)].groupby("kind").base_nmae.mean()

dobj = (dev.groupby(["inputs", "eta_c", "condition"])[["rel", "gap_regime"]].mean()
        .groupby(["inputs", "eta_c"]).mean())
dev_nocorr, dev_sel = dobj.loc[(SEL["inputs"], 0.0)], dobj.loc[(SEL["inputs"], SEL["eta_c"])]

eu_abl = v2.table_abl.replace("Which ingredient matters (2019, first seed).",
                              f"Components of the self-tuning calibrator on the {N_EU} unused European series (2019, "
                              "first seed).").replace("(proposed)", "(self-tuning)").replace(
    "of the proposed method against the row", "of the self-tuning calibrator against the row")
assert "(proposed)" not in eu_abl and "proposed method" not in eu_abl

# ------------------------------------------------------------------ text
r1, r2, r3, n1, n2 = (prim[k] for k in ("R1", "R2", "R3", "N1", "N2"))
al = v2.cmp("AggLin")
g_st = med(gef[gef.weather == 1], PR, ST)
g_fz = med(gef[gef.weather == 1], PR, "FuzzCal")
g_bt = med(gef[gef.weather == 1], PR, "Betting")
hm_st = sec(ST, "gap_hm")
cost_vs_inputs = med(us, PR, "v3-inputs-only")[0]
assert cost_vs_inputs > 0

body = f"""---
title: "Self-Tuning Takagi–Sugeno Calibration of Load, Wind and Solar Prediction Intervals: Pre-Specified Tests on European, US and Australian Data"
author: "[Author Name(s)]^1^ — [Department, Institution, City, Country] — Corresponding author: [email]"
---

# Abstract {{-}}

Online calibrators turn a point forecast into a prediction interval, but usually need a step size chosen in advance
and ignore operating conditions. We study a first-order Takagi–Sugeno fuzzy calibrator whose rules learn online which
step size to trust, and add a fuzzy correction layer that gives the final interval a long-run rule-wise coverage
property. Design choices used European data up to 2018; success criteria were committed before each test. On
{N_US} US load, wind and solar series (2023), the self-tuning calibrator lowered the interval score by a median
{abs(r1['median']):.1f} % per series against a fixed-step fuzzy calibrator, {abs(r2['median']):.1f} % against an
aggregated single threshold and {abs(r3['median']):.1f} % against parameter-free betting, replicating a test on
{N_EU} unused European series. It made coverage less even across conditions than the fixed-step calibrator. A
correction layer repaired this at a cost of about {cost_vs_inputs:.0f} % in score, and two change-rate inputs
improved the score; together they improved on self-tuning only slightly ({abs(n1['median']):.1f} %, not seen with a
ridge forecaster). On {N_AU} Australian sites, adding weather forecasts mattered far more than the choice of
calibrator: with the proposed method it lowered the day-ahead score by {abs(wx['winkler']['median']):.0f} %, and it
raised coverage during large changes by {min(RAMP_GAIN.values()):.0f} to {max(RAMP_GAIN.values()):.0f} points
depending on the online calibrator. The proposed method covered large changes less well there than self-tuning
alone. The fuzzy partition contributes much less than self-tuning, and the coverage property is asymptotic.

**Keywords:** probabilistic forecasting; conformal prediction; Takagi–Sugeno fuzzy system; online learning;
renewable energy; smart grid; reserve.

# 1. Introduction

Reserve sizing, unit commitment and storage scheduling depend on how uncertain a load or renewable forecast is [1].
A useful interval covers the outcome with its stated probability and is as narrow as possible, which the Winkler
score rewards [2]. Online calibrators such as adaptive conformal inference (ACI) [4] and conformal quantile tracking
[5] adjust a threshold after every miss, on top of any forecaster. Their step size must be fixed before the
conditions it will face are known, and one threshold cannot be wide in turbulent conditions and narrow in calm ones.
Fuzzy rules [3, 20] describe conditions with overlapping, readable regions, and aggregating several step sizes online
[9, 26] removes the need to choose one. We ask:

- **RQ1.** Does a self-tuning fuzzy calibrator improve the interval score on data that played no part in its design?
- **RQ2.** Which components are responsible?
- **RQ3.** Can a correction layer make coverage more even across conditions, and at what cost?
- **RQ4.** What do weather forecasts add, and how do the results hold under shift and large changes?

The contributions are (i) a Takagi–Sugeno calibrator with per-rule aggregation of step sizes under delayed feedback;
(ii) its combination with a post-hoc fuzzy correction layer, an application of group-conditional online conformal
prediction [32]; (iii) tests with criteria fixed in advance on {N_EU + N_US} unused series and {N_AU} sites with
weather forecasts, on three continents; and (iv) a report of which parts help, which do not, and what the intervals
imply for reserve quantities. The building blocks are established and no new conformal principle is claimed.

# 2. Related Work

**Online and weighted conformal prediction.** ACI adapts the miscoverage level after errors [4]; conformal PID
control tracks the score quantile and keeps long-run coverage when feedback is added to a bounded base prediction of
it [5]. Barber et al. weight calibration samples when exchangeability fails [6]. EnbPI [8], HopCPT [10] and
conformalized quantile regression [7] are other routes to intervals.

**Step sizes and delay.** Zaffran et al. aggregate adaptation rates [9]; Gibbs and Candès tune the step over time
[26]; tracking the best expert with shared weight is classical [27]; Bharti et al. remove the step size for
group-conditional prediction by betting [29]. Delay can be handled by interleaved learners [31].

**Group-conditional coverage and correction.** Multivalid methods give coverage over overlapping groups online
[16, 18]. Ramalingam et al. show that pinball-gradient updates on group weights between 0 and 1 (GCACI) give
membership-weighted coverage [32], and Angelopoulos et al. show that online correction of a black-box prediction
reaches a gradient equilibrium [18]. A fuzzy partition is one such set of groups. Localised methods adapt calibration
in covariate space [30].

**Energy applications.** Context-weighted calibration [11], group-conditional asymmetric intervals [13], ACI for
photovoltaic forecasting [14] and local-calibration analyses [12] are recent examples. Fuzzy prediction-interval
models have been used for microgrids [22].

# 3. Method

## 3.1 Setting

Let $y_t$ be the normalised load or generation at hour $t$ and $\\hat y_t$ a point forecast issued at $t-h$, with
residual $s_t = y_t - \\hat y_t$. The interval for $y_t$ is issued at $t-h$, so only $s_i$ with $i \\le t-h$ may be
used. Target miscoverage is $\\alpha = 0.1$, split equally, $a = \\alpha/2$. Each tail is calibrated separately; we
describe the upper one, and the lower one uses $-s_t$.

## 3.2 Rules, inputs and consequents

Rules are formed from the forecast level $z_1 = \\hat y_t$ and the recent error size $z_2$, the mean absolute value of
the latest 24 observed residuals. Each has three triangular sets centred at the 10th, 50th and 90th percentiles of
the initialisation period; the nine firing strengths $\\phi_{{r,t}}$ sum to one. Rule $r$ has a first-order consequent
$\\theta_r^\\top x_t$. The *self-tuning* calibrator uses $x_t = (1, \\tilde z_1, \\tilde z_2)$. The *proposed* method
adds two change inputs known at issue time: the change over the last three observed hours, $y_{{t-h}} - y_{{t-h-3}}$,
and the forecast ramp $\\hat y_t - y_{{t-h}}$. All inputs are standardised with initialisation statistics and clipped
to three standard deviations.

## 3.3 Self-tuning

Eight copies of the rule base run with relative step sizes 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2 and 0.4, scaled
by the standard deviation $\\sigma_0$ of the initialisation residuals. Copy $k$ predicts
$q^{{(k)}}_t = \\sum_r \\phi_{{r,t}}\\,\\theta_r^{{(k)\\top}} x_t$ and takes a pinball-loss gradient step [19] on its own
miss indicator $e^{{(k)}}_i$:

$$\\theta_r^{{(k)}} \\leftarrow \\theta_r^{{(k)}} + \\eta_k\\,(e^{{(k)}}_i - a)\\,\\phi_{{r,i}}\\,x_i .$$

Each rule keeps weights $w_{{r,k}}$ over the copies, updated by $w_{{r,k}} \\propto w_{{r,k}}
\\exp(-\\beta\\,\\phi_{{r,i}} L^{{(k)}}_i)$, where $L^{{(k)}}_i$ is the scaled pinball loss of copy $k$, followed by a
fixed share $\\gamma\\phi_{{r,i}}$ redistributed equally [27]; $\\beta$ = {v2.beta:g} and $\\gamma$ = {v2.share:g}.
The mixed offset is $\\tilde q_t = \\sum_r \\phi_{{r,t}} \\sum_k w_{{r,k}}\\,\\theta_r^{{(k)\\top}} x_t$.

## 3.4 Correction layer

The proposed method clips the mixed offset to $\\pm M$, with $M$ twice the largest absolute initialisation residual,
and adds a zero-order fuzzy term:

$$q_t = \\text{{clip}}(\\tilde q_t, -M, M) + \\sum_{{r=1}}^{{9}} \\phi_{{r,t}}\\,c_r, \\qquad
c_r \\leftarrow c_r + \\eta_c\\,(e_i - a)\\,\\phi_{{r,i}} .$$

Here $e_i$ is the miss indicator of the **final** offset $q_i$, $c_r$ starts at zero and
$\\eta_c$ = {SEL['eta_c']:g} $\\sigma_0$. The interval is $[\\hat y_t - q^{{lo}}_t,\\; \\hat y_t + q^{{up}}_t]$, with
crossed bounds replaced by their midpoint and bounds floored at zero.

## 3.5 Coverage property

**Proposition 1.** If $\\left| s_i \\right| \\le B$ and $\\eta = \\eta_c > 0$, then after $T$ delayed updates, for every rule
$r$ and whatever produced $\\tilde q$,

$$\\left| \\sum_{{i=1}}^{{T}} \\phi_{{i,r}}\\,(e_i - a) \\right| \\le
\\frac{{\\sqrt{{T\\left(2\\eta (B+M) + (2h-1)\\eta^2\\right)}}}}{{\\eta}} .$$

*Proof.* The score $u_i = s_i - \\text{{clip}}(\\tilde q_i)$ lies within $B+M$, and a miss of $q_i$ is a miss of
$u_i$ by the correction $p_i$ that was issued. With $g_i = e_i - a$,
$\\lVert c_{{i+1}} \\rVert^2 = \\lVert c_i \\rVert^2 + 2\\eta g_i \\phi_i^\\top c_i + \\eta^2 g_i^2 \\lVert \\phi_i
\\rVert^2$. At most $h-1$ updates separate $\\phi_i^\\top c_i$ from $p_i$, and $g_i p_i \\le B+M$ for hits and misses
alike. So each step adds at most $2\\eta(B+M) + (2h-1)\\eta^2$, and $c_{{T+1}} = \\eta \\sum_i g_i \\phi_i$. $\\square$

This is the known guarantee of online group-conditional conformal prediction [32, 16, 18] with a delay term, applied
to a clipped base offset; it is not a new result. It concerns membership-weighted miscoverage in the long run. At the
sample sizes used here the bound is too loose to certify any numerical coverage, and it refers to offsets before
crossed bounds are repaired.

![Structure of the self-tuning calibrator. The proposed method adds the change inputs and a correction layer after the per-rule mixing.]({v2.FIG}/fig1_framework.png){{width=6.0in}}

# 4. Experimental Design

{table_design}

**Data.** The European data are hourly national series from Open Power System Data [24, 25]; the unused set is every
series not used in development that passed completeness filters fixed in advance. The US data are hourly demand, wind
and solar generation by balancing authority from EIA-930 [33], years 2019–2024: {UC['load']} load, {UC['wind']} wind
and {UC['solar']} solar series at least 99 % complete with a mean of at least 50 MW, after removing gross errors.
2019–2020 train, 2021 initialises, 2022 is a run-in, 2023 is the test year and 2024 a later period. The Australian
data are {N_AU} anonymised wind and solar sites of GEFCom2014 [34] with ECMWF forecasts issued at 00 UTC for the next
24 h; h = 24 then means one issue per day. LightGBM [23] is the base forecaster throughout, with lagged values,
calendar terms and, only where stated, weather forecasts.

**Protocol.** The self-tuning design was chosen on {v2.N_DEV} European series up to 2018 and then tested on the unused
European series. The change inputs and correction step were chosen on {SEL['n_series']} European series up to 2018,
by score (inputs) and then by the smallest regime gap among steps costing at most 1 % in score (on 2018 data the
chosen step reduced the gap from {pct(dev_nocorr.gap_regime, 2)} to {pct(dev_sel.gap_regime, 2)} points). Protocols
were committed to a public repository before each test; the evaluation scripts of the last study were committed with
its results. This is a time-stamped record, not registration with an
independent registry. Two changes were made after a protocol was written: before the European test, the betting
baseline, which diverged under delay, was given interleaved copies and a tuning grid was widened; and after the
Australian results, a code audit found that two months of solar were not being scored, which was fixed and rerun
(the weather effect changed from −29.4 % to {wx['winkler']['median']:+.1f} %).

For the final method, the US tests were Holm-corrected over five comparisons: the three replications of self-tuning,
and score and regime gap against the self-tuning calibrator. “More even” required a significantly lower regime gap
with a median score change of at most +1 %; “more accurate” also required a significantly lower score. The weather
test compared score and ramp coverage at h = 24, Holm-corrected over two.

**Baselines.** Split conformal prediction, a context-kernel variant, ACI [4], the quantile tracker [5], a linear
tracker [18], a self-tuned linear calibrator without rules (aggregated linear), a fixed-step zero-order fuzzy calibrator, which is GCACI [32] with fuzzy memberships as groups, and two
adaptations of our own: an aggregated single-threshold tracker (after [26]) and parameter-free betting (after [29])
with interleaved copies. Their step sizes and weighting constants were carried over from the European development
data; nothing was retuned on US or Australian data. The base forecaster uses one random seed in the US and
Australian tests and five in the European one.

**Metrics.** Coverage, width and the Winkler score $W_\\alpha = (u-l) + \\frac{{2}}{{\\alpha}}\\max(l-y,0) +
\\frac{{2}}{{\\alpha}}\\max(y-u,0)$. The *regime gap* is the weighted absolute deviation from 90 % coverage over nine
crisp regimes of $(z_1, z_2)$; it favours methods built on these inputs. The *hour–month gap* is the same over hours
of the day and months, which no component uses. *Ramp coverage* is coverage in the 10 % of hours with the largest
realised change. Tests are two-sided Wilcoxon signed-rank tests over series [21] with Holm correction.

# 5. Results

## 5.1 Self-tuning on unused data (RQ1)

{table_rep}

All three pre-specified comparisons favour the self-tuning calibrator on the US series, as they did on the European
ones (Table 2), and the pattern persists in the later periods.

{table_us}

## 5.2 Components (RQ2)

{eu_abl}

On the European series, learned aggregation of step sizes and linear consequents account for the gain. A self-tuned
linear calibrator without rules is not distinguishable from the fuzzy one by the series-level test there (median
{al['median_rel_percent']:+.2f} %), and per-rule weighting adds nothing over shared weights. On the US series the
fuzzy version is slightly but significantly better: {al_us[0]:+.2f} % in 2023 ({al_us[1]} of {N_US} series) and
{al_us_later[0]:+.2f} % in 2024 ({al_us_later[1]}).

## 5.3 Correction layer and change inputs (RQ3)

{table_abl3}

![Interval score against evenness of coverage across regimes, US 2023. Lower and further left are better. Split CP is far off the scale and not shown.]({FIG3}/fig_tradeoff.png){{width=5.3in}}

The proposed method met its criterion for evenness: against the self-tuning calibrator the regime gap fell from
{pct(U.gap_regime[ST], 2)} to {pct(U.gap_regime[PR], 2)} points (lower on {n2['wins']} of {N_US} series). The
independent hour–month gap also fell, from {pct(U.gap_hm[ST], 2)} to {pct(U.gap_hm[PR], 2)} points
({hm_st['wins']} series). This largely repairs a weakness of self-tuning, whose regime gap ({pct(U.gap_regime[ST], 2)}
points) is well above that of the fixed-step fuzzy calibrator ({pct(U.gap_regime['FuzzCal'], 2)}; self-tuning is more
even on only {EVEN_ST} series). Compared with the fixed-step calibrator, the proposed method's regime gap is only a
little lower ({pct(U.gap_regime[PR], 2)} points, {EVEN_PR} series). The score criterion was met formally, median {n1['median']:+.2f} % (p = {n1['p']:.2f}), but
the improvement is weak: it holds on only {n1['wins']} series and its 95 % interval
[{n1['ci95'][0]:+.1f}, {n1['ci95'][1]:+.1f}] includes zero. It comes from solar ({solar_med[ST]:+.1f} %), while wind is
slightly worse ({wind_med_st:+.1f} %) and load unchanged ({load_med_st:+.1f} %).

The additions have opposite effects (Table 5). The change inputs improve the score, and the correction layer buys
evenness: with it the score is a median {cost_vs_inputs:.1f} % worse than with the inputs alone. Users who care only
about the average interval should omit the layer. The combination covers slightly less during large changes than the
self-tuning calibrator ({pct(U.ramp_coverage[PR])} % against {pct(U.ramp_coverage[ST])} %).

## 5.4 Weather forecasts (RQ4)

{table_weather}

![Australian sites with and without weather forecasts: day-ahead interval score and coverage during large changes.]({FIG3}/fig_weather.png){{width=6.2in}}

Weather forecasts improved the day-ahead score at all {N_AU} sites (median {wx['winkler']['median']:+.1f} %) and ramp
coverage at all {N_AU} (median {wx['ramp_coverage']['median']:+.1f} points). This dwarfs the differences between
calibrators: with weather inputs the proposed method is {abs(g_bt[0]):.1f} % better than betting ({g_bt[1]}/{N_AU}
sites) but not different from the fixed-step fuzzy calibrator ({g_fz[0]:+.1f} %, {g_fz[1]}/{N_AU}) or the self-tuning
one ({g_st[0]:+.1f} %, {g_st[1]}/{N_AU}).

The proposed method is not the best choice during large changes. Day-ahead, it covers them less well than the
self-tuning calibrator at {RAMP_VS[0][1]} of {N_AU} sites without weather inputs (median {RAMP_VS[0][0]:+.1f} points)
and at {RAMP_VS[1][1]} with them ({RAMP_VS[1][0]:+.1f}). This is one reason its weather gain in ramp coverage
({RAMP_GAIN[PR]:.1f} points) exceeds that of self-tuning ({RAMP_GAIN[ST]:.1f}), the fixed-step calibrator
({RAMP_GAIN['FuzzCal']:.1f}), ACI ({RAMP_GAIN['ACI']:.1f}) and betting ({RAMP_GAIN['Betting']:.1f}).

## 5.5 Shift, large changes and base forecaster (RQ4)

In 2024 the proposed method keeps {pct(UL.coverage[PR])} % coverage while split CP falls to
{pct(UL.coverage['SCP'])} %. When forecast errors are doubled from July 2023, it covers {pct(UD.coverage[PR])} %,
close to the self-tuning calibrator ({pct(UD.coverage[ST])} %) and below ACI ({pct(UD.coverage['ACI'])} %), and its
score is worse than the self-tuning calibrator's ({f(UD.winkler[PR], 3)} against {f(UD.winkler[ST], 3)}). The added
inputs and correction layer together do worse after this abrupt change; we did not separate their effects. During large changes no calibrator exceeds
{pct(U.ramp_coverage.drop('SCP').max())} % on the US data.

{table_ridge}

The LightGBM forecaster is very poor for US solar (mean error {pct(base_lgbm['solar'])} % of the training-period
scale) because capacity multiplied after the training years. Ridge regression, which extrapolates, gives
{pct(base_ridge['solar'])} %. With ridge, the advantage of self-tuning and the more even coverage of the proposed method
remain, but the proposed method's small score gain over the self-tuning calibrator disappears
({ridge_score[0]:+.2f} %, p = {ridge_score[3]:.2f}; Table 7).

## 5.6 Reserve quantities

{table_reserve}

At R = 20 the proposed method needs {save_pct(res_us, 20, 'ACI', PR):.0f} % less reserve-equivalent than ACI,
{save_pct(res_us, 20, 'FuzzCal', PR):.1f} % less than the fixed-step fuzzy calibrator and
{save_pct(res_us, 20, ST, PR):.1f} % less than the self-tuning one; for the unused European series the self-tuning
calibrator needs {save_pct(res_eu, 20, 'ACI', ST):.0f} % less than ACI. The variant without the correction layer needs
less still ({f(res_us.loc['v3-inputs-only', 20], 1)} GW), and at R = 50 the self-tuning calibrator is slightly cheaper than
the proposed method. These are quantities, not money: they ignore
prices, network limits, reserve sharing between areas and market timing, and the intervals are calibrated for the
ratio R = 20 only.

## 5.7 Computational cost

One two-sided interval takes about {timing['v3']:.0f} µs with the proposed method, {timing['TSK-agg']:.0f} µs with the
self-tuning calibrator and {timing['FuzzCal']:.0f} µs with the fixed-step one (Python, one CPU core). All are
negligible for hourly operation.

# 6. Discussion and Limitations

**RQ1:** yes for the score; self-tuning improved it on both unused collections, but made coverage less even across
regimes than a fixed-step fuzzy calibrator. **RQ2:** aggregation of step sizes and linear consequents matter most;
the fuzzy partition adds little to the score. **RQ3:** the correction layer restores even coverage, including on
groups it does not use, at a cost in score. **RQ4:** weather information is far more valuable than any change to the
calibrator, and abrupt changes remain the weak point.

For practice: invest first in weather inputs; use self-tuning to avoid choosing a step size; add the correction layer
where even coverage matters more than average score, noting that a fixed-step fuzzy calibrator is nearly as even and
much cheaper to run; prefer self-tuning without the added inputs and layer where coverage of large day-ahead changes
matters; and treat a self-tuned linear calibrator as a close, simpler alternative.

Limitations: (i) the coverage property is asymptotic and known; (ii) the gains of the correction stage are small for
the score; (iii) the US test uses no weather data, its base forecaster is weak for solar, and EIA's adjusted values
were revised after the fact, so they were not available in real time; (iv) the Australian records are short, with nine
to twelve months of training, and the ECMWF dissemination delay is ignored; (v) the aggregated and betting baselines
are our adaptations; (vi) series within one collection share weather and are not independent; (vii) HopCPT [10] and
deep probabilistic forecasters were not evaluated.

# 7. Conclusion

A Takagi–Sugeno calibrator that learns its step size online improved prediction intervals on data from Europe and the
United States that played no part in its design. A fuzzy correction layer made coverage more even at some cost in
score. Weather forecasts improved the intervals far more than either. Future work should combine weather inputs with
calibration at scale and address abrupt changes.

# Declarations {{-}}

**Data availability.** All data are public [25, 33, 34]. Code, protocols, configuration and result files are at
https://github.com/Bhargavteja-9779/c_d_1.

**Use of generative AI.** An AI assistant (Claude, Anthropic) was used to help design the study, write and run the
code, and draft the manuscript. The authors must verify the content and take responsibility for it.
*[Authors: confirm or revise this statement according to the publisher's policy before submission.]*

**Competing interests.** *[To be completed by the authors.]* **Funding.** *[To be completed by the authors.]*
"""

entries = v2.entries + [
    "[32] R. Ramalingam, S. Kiyani, A. Roth, \"The relationship between no-regret learning and online conformal "
    "prediction,\" arXiv:2502.10947, 2025.",
    "[33] U.S. Energy Information Administration, \"Hourly Electric Grid Monitor (Form EIA-930), six-month balance "
    "files, 2019–2024,\" accessed 30 December 2026. https://www.eia.gov/electricity/gridmonitor/",
    "[34] T. Hong, P. Pinson, S. Fan, H. Zareipour, A. Troccoli, R.J. Hyndman, \"Probabilistic energy forecasting: "
    "Global Energy Forecasting Competition 2014 and beyond,\" *Int. J. Forecast.*, vol. 32, no. 3, pp. 896–913, 2016. "
    "doi:10.1016/j.ijforecast.2016.02.001",
]
md = body + "\n# References {-}\n\n" + "\n\n".join(entries) + "\n"


def cover_letter(path):
    title = body.split('title: "')[1].split('"')[0]
    paras = [
        "To the Programme Committee, SAGAR2027",
        f"We submit the manuscript \"{title}\" for consideration.",
        "The paper studies a fuzzy calibrator that turns any point forecast into prediction intervals and learns its "
        f"own step size online under feedback delay. On {N_US} US load, wind and solar series that played no part in "
        "its design, it improved the interval score over three pre-specified alternatives (median "
        f"{abs(r1['median']):.1f} to {abs(r2['median']):.1f} %). A correction layer made coverage more even across "
        "conditions at some cost in score, and weather forecasts mattered much more than the choice of calibrator. The paper states these limits openly. The work fits the conference theme of soft "
        "computing applications in smart grids and renewable energy.",
        "[Authors to confirm before sending:] The work is original, is not under consideration elsewhere, and all "
        "authors approve the submission. Use of an AI assistant is declared in the manuscript.",
        "Sincerely,", "[Corresponding author name]", "[Affiliation]", "[Email]"]
    doc = Document()
    for t in paras:
        doc.add_paragraph(t)
    doc.save(path)


def main():
    os.makedirs(OUT, exist_ok=True)
    text = finalise_references(caption_numbers(md))
    src = os.path.join(OUT, "manuscript_source.md")
    open(src, "w").write(text)
    ref = os.path.join(OUT, "_reference.docx")
    docx_style.reference(ref)
    docx = os.path.join(OUT, "SelfTuningFuzzy_SAGAR2027_v3.docx")
    pypandoc.convert_file(src, "docx", format="markdown+tex_math_dollars+pipe_tables+implicit_figures+table_captions",
                          outputfile=docx, extra_args=[f"--reference-doc={ref}"])
    docx_style.postprocess(docx)
    doc = Document(docx)                                   # a little air between a table and the text after it
    for t in doc.tables:
        nxt = t._tbl.getnext()
        if nxt is not None and nxt.tag.endswith("}p"):
            Paragraph(nxt, doc._body).paragraph_format.space_before = Pt(8)
    doc.save(docx)
    os.remove(ref)
    soffice = shutil.which("soffice")
    if soffice:
        subprocess.run([soffice, "--headless", "--convert-to", "pdf", "--outdir", OUT, docx], check=True,
                       capture_output=True)
    cover_letter(os.path.join(OUT, "cover_letter.docx"))
    print("written", docx)


if __name__ == "__main__":
    main()
