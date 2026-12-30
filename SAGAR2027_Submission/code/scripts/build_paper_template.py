"""Six-page version of the v3 paper inside the conference template (Springer LNCS style).

Author details are read from code/data/authors.json (not committed: the repository is public), else placeholders
are printed. The template is not redistributed: put it at code/data/template.docx or set TEMPLATE_DOCX.
All reported numbers come from build_manuscript_v3 / v2, which read ../results.
"""
import copy
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import pypandoc
from scipy import stats
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_manuscript_v2 as v2                                                    # noqa: E402
import build_manuscript_v3 as v3                                                    # noqa: E402
import paper_figures                                                                # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
TEMPLATE = os.environ.get("TEMPLATE_DOCX", os.path.join(HERE, "..", "data", "template.docx"))
OUT, FIG = os.path.join(ROOT, "manuscript", "v3_template"), os.path.join(ROOT, "figures", "v3")
TITLE = "How Wrong Can the Forecast Be? Self-Tuning Fuzzy Error Bands for Load, Wind and Solar Power"
RUNNING = "Self-Tuning Fuzzy Error Bands for Grid Forecasts"
AUTHORS_FILE = os.path.join(HERE, "..", "data", "authors.json")
WHO = (json.load(open(AUTHORS_FILE)) if os.path.exists(AUTHORS_FILE) else
       {"authors": ["[First Author]", "[Second Author]"], "affiliation": "[Department, Institution, City, Country]",
        "corresponding_name": "[Corresponding author name]", "corresponding_email": "[corresponding author email]"})
ST, PR, U, pct, f = v3.ST, v3.PR, v3.U, v3.pct, v3.f
N_US, N_EU, N_AU = v3.N_US, v3.N_EU, v3.N_AU
r1, r2, r3, n1, n2 = v3.r1, v3.r2, v3.r3, v3.n1, v3.n2

REFS = {
    "devil": "de Vilmarest, J., Browell, J., Fasiolo, M., Goude, Y., Wintenberger, O.: Adaptive probabilistic "
             "forecasting of electricity (net-)load. IEEE Trans. Power Syst. **39**(2), 4154–4163 (2024)",
    "podkopaev": "Podkopaev, A., Xu, D., Lee, K.-C.: Adaptive conformal inference by betting. In: ICML 2024. PMLR, "
                 "vol. 235, pp. 40886–40907 (2024)",
    "guan": "Guan, L.: Localized conformal prediction: a generalized inference framework for conformal prediction. "
            "Biometrika **110**(1), 33–50 (2023)",
    "gneiting": "Gneiting, T., Raftery, A.E.: Strictly proper scoring rules, prediction, and estimation. J. Am. Stat. "
                "Assoc. **102**(477), 359–378 (2007)",
    "aci": "Gibbs, I., Candès, E.J.: Adaptive conformal inference under distribution shift. In: Advances in Neural "
           "Information Processing Systems 34 (2021)",
    "pid": "Angelopoulos, A.N., Candès, E.J., Tibshirani, R.J.: Conformal PID control for time series prediction. In: "
           "Advances in Neural Information Processing Systems 36 (2023)",
    "zaffran": "Zaffran, M., Féron, O., Goude, Y., Josse, J., Dieuleveut, A.: Adaptive conformal predictions for time "
               "series. In: ICML 2022. PMLR, vol. 162, pp. 25834–25866 (2022)",
    "dtaci": "Gibbs, I., Candès, E.J.: Conformal inference for online prediction with arbitrary distribution shifts. "
             "J. Mach. Learn. Res. **25**(162), 1–36 (2024)",
    "herbster": "Herbster, M., Warmuth, M.K.: Tracking the best expert. Mach. Learn. **32**(2), 151–178 (1998)",
    "bharti": "Bharti, B., Pal, A., Teneggi, J., Sulam, J.: Parameter-free and group conditional online conformal "
              "prediction. arXiv:2606.00419 (2026)",
    "gcaci": "Ramalingam, R., Kiyani, S., Roth, A.: The relationship between no-regret learning and online conformal "
             "prediction. In: ICML 2025. PMLR, vol. 267, pp. 51060–51078 (2025)",
    "ts": "Takagi, T., Sugeno, M.: Fuzzy identification of systems and its applications to modeling and control. IEEE "
          "Trans. Syst. Man Cybern. **SMC-15**(1), 116–132 (1985)",
    "saez": "Sáez, D., Ávila, F., Olivares, D., Cañizares, C., Marín, L.: Fuzzy prediction interval models for "
            "forecasting renewable resources and loads in microgrids. IEEE Trans. Smart Grid **6**(2), 548–556 (2015)",
    "opsd": "Open Power System Data: Data package Time series, version 2020-10-06. "
            "https://doi.org/10.25832/time_series/2020-10-06",
    "eia": "U.S. Energy Information Administration: Hourly Electric Grid Monitor (Form EIA-930). "
           "https://www.eia.gov/electricity/gridmonitor/, accessed 30 December 2026",
    "gefcom": "Hong, T., Pinson, P., Fan, S., Zareipour, H., Troccoli, A., Hyndman, R.J.: Probabilistic energy "
              "forecasting: Global Energy Forecasting Competition 2014 and beyond. Int. J. Forecast. **32**(3), "
              "896–913 (2016)",
    "lgbm": "Ke, G., et al.: LightGBM: a highly efficient gradient boosting decision tree. In: Advances in Neural "
            "Information Processing Systems 30, pp. 3146–3154 (2017)",
}


# ------------------------------------------------------------------ numbers computed from the raw results
def per_series(frame, a, b, col="winkler"):
    """Median per-series change (%) of method a against b, and the number of series on which a is lower."""
    t = frame.groupby(["method", "series"])[col].mean()
    d = (t[a] / t[b] - 1) * 100
    return float(np.median(d)), int((d < 0).sum()), len(d)


def facts():
    us = v3.us[v3.us.period == "test"]
    later = v3.us[v3.us.period == "later"]
    doubled = v3.us[v3.us.period == "doubled"]
    conf = pd.read_csv(os.path.join(ROOT, "results", "v2", "confirmation_raw.csv"))
    conf = conf[conf.seed == conf.seed.min()]
    eu19 = conf[conf.period == "test2019"]
    ridge = v3.ridge[v3.ridge.period == "test"]
    gef = v3.gef[v3.gef.period == "test"]
    day = gef[gef.h == 24]
    nosolar = us[~us.series.str.startswith("solar")]
    mae = pd.read_csv(os.path.join(ROOT, "results", "v3", "persistence.csv"))
    worse = mae.groupby(["kind", "h"])[["model_mae", "persistence_mae"]].mean()
    assert all(worse.loc[k].model_mae > worse.loc[k].persistence_mae for k in (("solar", 1), ("solar", 24), ("wind", 1)))
    assert ridge.base_nmae.mean() < us.base_nmae.mean()
    # "on every series": hour-ahead, self-tuning against the fixed-step and betting calibrators
    for frame, others in ((us, ("FuzzCal", "AggQT", "Betting")), (later, ("FuzzCal", "AggQT", "Betting")),
                          (eu19, ("FuzzCal", "Betting")), (conf[conf.period == "shift2020"], ("FuzzCal", "Betting")),
                          (gef[gef.weather == 0], ("FuzzCal", "Betting")), (gef[gef.weather == 1], ("FuzzCal", "Betting"))):
        for b in others:
            r = per_series(frame[frame.h == 1], ST, b)
            assert r[1] == r[2], (b, r)
    group = lambda w, m: day[(day.weather == w) & (day.method == m)].groupby("series").winkler.mean()
    test = lambda w, b: stats.wilcoxon(group(w, PR), group(w, b)).pvalue
    assert test(1, "FuzzCal") > 0.05 and test(1, ST) > 0.05
    dt = doubled.groupby(["method", "series"]).winkler.mean()
    diff = (dt[PR] - dt[ST]).sort_values(ascending=False)
    assert all(name.startswith("solar") for name in diff.head(3).index) and diff.head(3).sum() > 0.99 * diff.sum()
    cover = lambda f, m: f[f.method == m].coverage.mean() * 100
    # physical units: band width and power outside it, per series in MW, summed over the series (GW)
    u = us.assign(band=us.width * us.scale_mw / 1000, out=(us.winkler - us.width) / 20 * us.scale_mw / 1000)
    band = {h: u[u.h == h].groupby("method").band.sum() for h in (1, 24)}
    outside = u.groupby(["method", "series"]).out.mean().groupby("method").sum()
    cost = pd.DataFrame(v3.S["reserve_us"]).set_index(["ratio", "method"]).mw / 1000
    assert all(cost[(r, m)] < cost[(r, b)] for r in (5, 10, 20, 50) for m in (PR, ST) for b in ("ACI", "FuzzCal", "Betting"))
    for h in (1, 24):      # "at 90 % coverage"
        assert all(abs(cover(us[us.h == h], m) - 90) < 1 for m in (PR, "FuzzCal", "Betting", "ACI"))
    rw = ridge.assign(band=ridge.width * ridge.scale_mw / 1000)
    ridge_band = {h: rw[rw.h == h].groupby("method").band.sum() for h in (1, 24)}
    assert ridge_band[24]["Betting"] < ridge_band[24][PR]      # stated in the gigawatt paragraph
    assert f"{abs(per_series(ridge, ST, 'FuzzCal')[0]):.1f}" == f"{abs(per_series(ridge, ST, 'Betting')[0]):.1f}"
    med_width = {h: per_series(us[us.h == h], PR, "FuzzCal", "width")[0] for h in (1, 24)}
    assert per_series(ridge, PR, ST)[0] >= 0 and per_series(nosolar, PR, ST)[0] >= 0    # "not at all"
    assert abs(cover(us, PR) - cover(us, "FuzzCal")) < 0.2
    return {
        "scp_us": cover(us, "SCP"), "scp_eu": cover(eu19, "SCP"), "scp_nosolar": cover(nosolar, "SCP"),
        "band": band, "ridge_band": ridge_band, "med_width": med_width, "outside": outside, "cost": cost, "full_cov": cover(us, PR), "width": per_series(us, PR, "FuzzCal", "width"),
        "ridge_fuzz": per_series(ridge, ST, "FuzzCal"), "ridge_bet": per_series(ridge, ST, "Betting"),
        "ridge_full": per_series(ridge, PR, ST),
        "shared": per_series(eu19, ST, "TSK-agg-global"), "nosolar_full": per_series(nosolar, PR, ST),
        "nosolar_self": [per_series(nosolar, ST, b) for b in ("FuzzCal", "AggQT", "Betting")],
        "inputs": per_series(us, "v3-inputs-only", ST), "layer": per_series(us, "v3-correction-only", ST),
        "h1": per_series(us[us.h == 1], PR, ST), "h24": per_series(us[us.h == 24], PR, ST),
        "full": [per_series(us, PR, b) for b in ("FuzzCal", "AggQT", "Betting")],
        "full1": [per_series(us[us.h == 1], PR, b) for b in ("FuzzCal", "AggQT", "Betting")],
        "full24": [per_series(us[us.h == 24], PR, b) for b in ("FuzzCal", "AggQT", "Betting")],
        "au_fixed": per_series(day[day.weather == 0], ST, "FuzzCal"),
        "bet24": per_series(day[day.weather == 1], PR, "Betting"),
        "noweather": per_series(day[day.weather == 0], PR, ST), "noweather_p": test(0, ST),
        "doubled": (dt[PR].mean(), dt[ST].mean(), int((diff < 0).sum())),
    }


# ------------------------------------------------------------------ text
def content():
    """List of (kind, payload). Citations are written {key} or {key,key}."""
    B = []

    def add(kind, *payload):
        B.append((kind, payload[0] if len(payload) == 1 else payload))

    F = facts()
    cost, us_cost = v3.cost_vs_inputs, F["layer"][0]
    ramp_max = U.ramp_coverage.drop("SCP").max()
    europe = {row[2]: row[6] for row in v2.abl_rows}                    # "Δ % (won)" by ingredient
    avg, fixed = (abs(float(europe[k].split()[0])) for k in ("Plain average", "Fixed step"))
    res_us = v3.res_us
    later = [abs(v3.later[m]["median"]) for m in ("FuzzCal", "AggQT", "Betting")]
    eu = [v2.cmp(m) for m in ("FuzzCal", "AggQT", "Betting")]
    eu20 = [abs(v2.cmp(m, "shift2020")["median_rel_percent"]) for m in ("FuzzCal", "AggQT", "Betting")]
    wins = [next(r for r in v3.S["primary_us"] if r["b"] == m and r["a"] == ST)["wins"]
            for m in ("FuzzCal", "AggQT", "Betting")]

    add("papertitle", TITLE)
    add("author", " and ".join(WHO["authors"]))
    add("address", WHO["affiliation"])
    add("address", f"Corresponding author: {WHO['corresponding_name']}, {WHO['corresponding_email']}")
    abstract = (
        "Grid operators need load, wind and solar forecasts, and also how wrong these may be. A band set once goes "
        f"stale: built to miss 1 hour in 10, it missed 1 in {100 / (100 - F['scp_us']):.0f} on US data (1 in "
        f"{100 / (100 - F['scp_nosolar']):.0f} without solar). We present a Takagi–Sugeno fuzzy calibrator that tunes its own step size "
        "online, with an optional correction layer and two extra inputs; it sits on a point forecaster "
        f"without retraining it. On {N_US} unseen US series the self-tuning calibrator had a lower (better) interval score "
        "than fixed-step fuzzy, aggregated-tracker and betting calibrators, by a median "
        f"{abs(r1['median']):.1f}, {abs(r2['median']):.1f} and {abs(r3['median']):.1f} %, and hour-ahead it beat all three on every series "
        "(post hoc). It covers less evenly across conditions than fixed-step; the correction layer fixes that at "
        f"about {cost:.0f} % worse score. With both additions, summed US hour-ahead widths fall from "
        f"{F['band'][1]['FuzzCal']:.0f} to {F['band'][1][PR]:.0f} GW against fixed-step ({F['ridge_band'][1]['FuzzCal']:.0f} to "
        f"{F['ridge_band'][1][PR]:.0f} GW with a ridge forecaster; post hoc). At {N_AU} Australian sites, weather forecasts "
        f"cut the full method's day-ahead score by a median {abs(v3.wx['winkler']['median']):.0f} %, far more than changing the "
        "calibrator. Large sudden changes remain poorly covered.")
    assert len(abstract.split()) <= 250, len(abstract.split())
    add("abstract", "**Abstract.** " + abstract)
    add("keywords", "**Keywords:** Conformal Prediction, Takagi–Sugeno Fuzzy System, Online Learning, Probabilistic "
                    "Forecasting, Smart Grid.")

    add("heading1", "Why a Forecast Needs an Error Band")
    add("p1a", "Grid operators set reserves and schedule storage from load, wind and solar forecasts, so they need to "
               "know how wrong these may be {gefcom}. A 90 % prediction interval should contain the outcome nine times "
               "in ten and be narrow; the interval (Winkler) score rates both (lower is better): width plus 20 times how far "
               "the outcome falls outside {gneiting}. A *calibrator* is a small add-on that puts this interval "
               "around any point forecast (Fig. 1). Adaptive conformal inference (ACI) {aci} and quantile tracking {pid} adjust it after "
               "each outcome, typically with a preset step size.")
    add("p", "A step size can instead be learned by mixing several {zaffran,dtaci}, also for load forecasts {devil}, or "
             "avoided by betting {podkopaev,bharti}. Group-weighted updates give coverage over overlapping groups "
             "{gcaci}, and Takagi–Sugeno rules {ts} have built microgrid prediction intervals {saez}. We add (i) a "
             "Takagi–Sugeno calibrator that learns its step sizes online, plus a fuzzy correction layer; (ii) "
             f"pre-planned tests on {N_EU + N_US} unused series and {N_AU} sites with weather forecasts; and (iii) an analysis of its limits. We claim no new conformal principle.")
    add("figure", "week")
    add("figurecaption", "**Fig. 1.** Day-ahead 90 % bands, 3–9 April 2023, largest US series of each type (preset rule).")

    add("heading1", "The Self-Tuning Calibrator")
    add("heading2", "Nine Fuzzy Rules That Tune Themselves")
    add("p1a", f"Let $y_t$ be load or generation at hour $t$, divided by its training 99.5th "
               "percentile, $\\hat y_t$ its forecast made $h$ hours earlier, and $s_t = y_t - \\hat y_t$; only $s_i$ "
               "with $i \\le t-h$ are available. We allow 10 % misses, so each side has $a = 0.05$; we describe the "
               "upper one (the lower uses $-s_t$). Rules use the forecast level $z_1 = \\hat y_t$ and the recent error "
               "size $z_2$, the mean absolute residual of the last 24 observed hours (Fig. 2). Three triangular sets per input, "
               "at the 10th, 50th and 90th percentiles of an initialisation period, give nine rules with firing "
               "strengths $\\phi_{r,t}$ summing to one. Rule $r$ sets a margin $\\theta_r^\\top x_t$, with "
               "$x_t = (1, \\tilde z_1, \\tilde z_2)$, where $\\tilde z$ is $z$ standardised and clipped to $\\pm 3$. "
               "Each rule runs eight experts with step sizes $\\eta_k$ of 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2 and "
               "0.4 times $\\sigma_0$, the standard deviation of the initialisation residuals; all start from the "
               "residuals' 95th percentile as intercept and zero slopes. Each takes a pinball-loss gradient step on its "
               "own misses $e_i^{(k)}$:")
    add("equation", "\\theta_r^{(k)} \\leftarrow \\theta_r^{(k)} + \\eta_k (e_i^{(k)} - a) \\phi_{r,i} x_i \\,.")
    add("p1a", "Each rule keeps expert weights $w_{r,k}$, updated by exponential weighting (rate "
               f"{v2.beta:g}) of each expert's firing-weighted pinball loss in units of $\\sigma_0$, plus a "
               f"{v2.share:g} uniform mix {{herbster}}. The *self-tuning* calibrator's upper margin is")
    add("equation", "\\tilde q_t = \\sum_r \\phi_{r,t} \\sum_k w_{r,k} \\theta_r^{(k) \\top} x_t \\,.")
    add("heading2", "A Fuzzy Correction for Uneven Coverage")
    add("p1a", "The *full* method adds two inputs to $x_t$, the last three-hour change $y_{t-h} - y_{t-h-3}$ and the "
               "forecast ramp $\\hat y_t - y_{t-h}$, and adds a zero-order fuzzy correction to the clipped margin:")
    add("equation", "q_t = \\text{clip}(\\tilde q_t, -M, M) + \\sum_r \\phi_{r,t} c_r, \\quad "
                    "c_r \\leftarrow c_r + \\eta_c (e_i - a) \\phi_{r,i} \\,.")
    add("p1a", "Here $M$ is twice the largest absolute initialisation residual, $e_i$ marks a miss of the *final* "
               f"margin $q_i$; $c_r$ starts at zero and $\\eta_c = {v3.SEL['eta_c']:g} \\sigma_0$. The interval is "
               "$[\\hat y_t - q_t^{lo}, \\hat y_t + q_t^{up}]$, where bounds that cross become their midpoint and none "
               "goes below zero. A known group-conditional guarantee {gcaci} also holds for this layer under delay (proof "
               "online), but only in the long run.")
    add("figure", "architecture")
    add("figurecaption", "**Fig. 2.** The full method with its values for PJM load, day-ahead, 5 April 2023 18:00 UTC "
                         "(upper margins). Stages 2–4 are *self-tuning*; stage 5 and two inputs make it *full*.")

    add("heading1", "Testing on Unseen Grids")
    add("p1a", f"Europe {{opsd}}: self-tuning was designed on {v2.N_DEV} national series (2015–18) and tested on "
               f"{N_EU} others (2019; 2020 to September). United States {{eia}}: {v3.UC['load']} load, "
               f"{v3.UC['wind']} wind and {v3.UC['solar']} solar series, at least 99 % complete and above 50 MW on "
               "average; training 2019–20, initialisation 2021 (also sets the fixed margins), run-in 2022, test 2023, "
               f"later period 2024. Australia {{gefcom}}: {N_AU} wind and solar sites; day-ahead weather is the ECMWF "
               "run of 00 UTC (lead 1–24 h). Horizons are 1 h and 24 h; the forecaster is LightGBM {lgbm}.")
    add("p", f"The added inputs and $\\eta_c$ were chosen on {v3.SEL['n_series']} European series up to 2018. "
             "Protocols were publicly committed before each test (a time stamp, not a registry; one study's scripts "
             "came with its results). Primary tests used Holm correction; “more even” meant a significantly smaller "
             "regime gap, score at most 1 % worse. Deviations: betting ran as $h$ copies because of delay, our weighting grid "
             "widened, and two unscored Australian solar months restored post hoc.")
    add("p", "Baselines, with settings from Europe: split conformal (one fixed margin), a context-kernel variant "
             "{guan}, ACI {aci}, quantile {pid} and linear trackers, a self-tuned linear calibrator, zero-order "
             "fixed-step fuzzy {gcaci}, and our adaptations of an aggregated tracker {dtaci} and of betting "
             "{bharti}. The *regime gap* is the weighted mean absolute deviation from 90 % coverage over the nine "
             "$(z_1, z_2)$ regimes, favouring methods that use them; the *hour–month gap* uses hours and months. *Large "
             "changes* are the 10 % of hours with the largest $\\left| y_t - y_{t-h} \\right|$. Europe averages "
             "five seeds (one for ablations); tests are Wilcoxon signed-rank over series.")

    add("heading1", "What We Found")
    add("heading2", "Better Scores on Unseen Data")
    add("p1a", f"Fixed margins, aimed at 90 %, covered {F['scp_us']:.1f} % in the US in 2023 ({F['scp_nosolar']:.1f} % "
               f"without its weak solar forecasts) and {F['scp_eu']:.1f} % in Europe in "
               f"2019; summed over US series, {F['outside']['SCP']:.1f} GW on average fell outside them, against "
               f"{F['outside'][ST]:.1f} GW for self-tuning. On US 2023, self-tuning scored a median {abs(r1['median']):.1f}, {abs(r2['median']):.1f} and "
               f"{abs(r3['median']):.1f} % below the fixed-step, aggregated and betting calibrators (better on "
               f"{wins[0]}, {wins[1]} and {wins[2]} of {N_US}; Holm $p < 0.001$; Fig. 3a), so too without solar. The "
               f"gains were {later[0]:.1f}, {later[1]:.1f} and {later[2]:.1f} % on US 2024, "
               f"{abs(eu[0]['median_rel_percent']):.1f}, {abs(eu[1]['median_rel_percent']):.1f} and "
               f"{abs(eu[2]['median_rel_percent']):.1f} % in Europe in 2019, and {eu20[0]:.1f}, {eu20[1]:.1f} and "
               f"{eu20[2]:.1f} % in 2020. Hour-ahead (post hoc) it beat fixed-step and betting on every series "
               f"({N_US} US, {N_EU} European, {N_AU} Australian); day-ahead, its edge over fixed-step shrank, and was not significant in Australia. With ridge forecasts, more accurate on US data, the gains over fixed-step and betting were "
               f"{abs(F['ridge_fuzz'][0]):.1f} % (post hoc).")
    add("p", f"Learning the weights matters: in Europe 2019 self-tuning beat plain averaging of the experts by {avg:.1f} % and "
             f"one preset step in the same rules by {fixed:.1f} %. In Europe, per-rule weights did not beat shared ones, and dropping the rules "
             f"cost only {abs(v3.al['median_rel_percent']):.2f} % (not significant; a significant {abs(v3.al_us[0]):.2f} % in the US).")

    add("heading2", "Evening Out the Coverage")
    add("p1a", f"Self-tuning covers less evenly than fixed-step (regime gap, Table 1). The full method narrowed it "
               f"on {n2['wins']} of {N_US} series, passing the preset evenness test; its hour–month gap, on inputs no calibrator "
               f"uses, is the lowest in Table 1. The correction layer adds evenness for {us_cost:.1f} % worse score; the added "
               f"inputs gain {abs(F['inputs'][0]):.1f} %. Together they beat self-tuning by only {abs(n1['median']):.2f} % ("
               f"{abs(F['h1'][0]):.1f} % better hour-ahead, {F['h24'][0]:.1f} % worse day-ahead), and not at all without solar or with ridge. "
               f"Secondary tests: the *full* method beat fixed-step, aggregated and betting by "
               f"{abs(F['full'][0][0]):.1f}, {abs(F['full'][1][0]):.1f} and {abs(F['full'][2][0]):.1f} % "
               f"({abs(F['full1'][0][0]):.1f}, {abs(F['full1'][1][0]):.1f} and {abs(F['full1'][2][0]):.1f} % hour-ahead), at "
               f"{v3.timing['v3']:.0f} µs per interval (fixed-step {v3.timing['FuzzCal']:.0f}).")
    names = [("SCP", "Split conformal"), ("ACI", "ACI"), ("QT", "Quantile tracker"),
             ("KernelCP", "Context-kernel"), ("LinQT", "Linear tracker"),
             ("AggQT", "Aggregated tracker"), ("AggLin", "Self-tuned linear"),
             ("Betting", "Betting"), ("FuzzCal", "Fixed-step fuzzy"), (ST, "Self-tuning fuzzy"),
             ("v3-inputs-only", "Self-tuning + inputs"), ("v3-correction-only", "Self-tuning + layer"),
             (PR, "**Full (both)**")]
    B1, B24 = F["band"][1], F["band"][24]
    rows = [["Method", "Cov. %", "Score", "1 h, GW", "24 h, GW", "Regime gap", "Hour–month gap",
             "Large-change cov. %"]]
    for m, name in names:
        rows.append([name, pct(U.coverage[m]), f(U.winkler[m], 3), f(B1[m], 1), f(B24[m], 1), pct(U.gap_regime[m], 2),
                     pct(U.gap_hm[m], 2), pct(U.ramp_coverage[m])])
    add("heading2", "Weather Helps Most; Sudden Changes Stay Hard")
    gain1 = [(1 - v3.day.loc[(k, 1, 1)].winkler / v3.day.loc[(k, 1, 0)].winkler) * 100 for k in ("wind", "solar")]
    wind1 = [v3.day.loc[("wind", 1, w)].ramp_coverage for w in (0, 1)]
    add("p1a", f"Weather forecasts cut the full method's day-ahead score at all {N_AU} sites (median "
               f"{abs(v3.wx['winkler']['median']):.1f} %, Fig. 3b), far more than any choice of calibrator. Day-ahead with weather, the full method beat betting by {abs(F['bet24'][0]):.1f} % but not fixed-step or self-tuning; without weather, it was {F['noweather'][0]:.1f} % worse than self-tuning (uncorrected $p = {F['noweather_p']:.3f}$). "
               f"Weather raised large-change coverage by {min(v3.RAMP_GAIN.values()):.0f}–"
               f"{max(v3.RAMP_GAIN.values()):.0f} points in adaptive calibrators (Fig. 3c: full method). Day-ahead, the "
               f"full method covers large changes less well than self-tuning (Australia, no weather: median {abs(v3.RAMP_VS[0][0]):.1f} "
               "points; in the US, due to its added inputs). "
               f"Hour-ahead, weather cut scores only {min(gain1):.0f}–{max(gain1):.0f} %; the *full* method covered {pct(wind1[0])} % of large wind changes without it, {pct(wind1[1])} % with it.")
    add("tablecaption", f"**Table 1.** US 2023, {N_US} series × 2 horizons; target 90 %; GW: summed mean widths.")
    add("table", rows, [29, 11, 11, 14, 14, 13, 16, 14])

    c = F["cost"]
    R1, R24 = F["ridge_band"][1], F["ridge_band"][24]
    add("p1a", f"**What this means in gigawatts** (widths: post hoc). Summed over the {N_US} series (solar: daylight; no "
               f"netting between areas), the full method's hour-ahead band is {B1[PR]:.0f} GW against {B1['FuzzCal']:.0f} for "
               f"fixed-step, at about 90 % coverage (Table 1); with a ridge forecaster, {R1[PR]:.0f} against {R1['FuzzCal']:.0f}. "
               f"Day-ahead: {B24[PR]:.0f} against {B24['FuzzCal']:.0f}; with ridge, betting is narrower "
               f"({R24['Betting']:.0f} against {R24[PR]:.0f}). Per series, the *full* method was a median {abs(F['med_width'][1]):.0f} % narrower "
               f"than fixed-step hour-ahead (mostly from the added inputs), {abs(F['med_width'][24]):.1f} % day-ahead. The "
               "pre-listed cost (width + $R$ × power outside) favoured *full* over fixed-step, betting and ACI (LightGBM; "
               "$R$ = 5, 10, 20, 50).")

    add("figure", "results")
    add("figurecaption", "**Fig. 3.** (a) Self-tuning on each US series (bar: median). (b, c) Day-ahead results of the "
                         "full method at 3 solar and 10 wind sites in Australia.")
    add("heading1", "What Grid Operators Can Take Away")
    add("p1a", f"Self-tuning beat three rival calibrators in median score on unseen data, with no hand-set step size "
               f"({v3.timing['TSK-agg']:.0f} µs per interval). For day-ahead use, get weather "
               "information first. Prefer the full method hour-ahead or for even "
               "coverage, and self-tuning where large day-ahead changes matter. In sharp ramps, do not rely on these "
               "bands alone.")
    add("p", "Limitations: US day-ahead solar forecasts are worse than persistence, hour-ahead solar and wind no better; "
             "US data are revised and have no weather; actuals are assumed instant; Australian records are short and "
             "ECMWF delay is ignored; series are not independent.")
    add("acknowlegments", "**Acknowledgments.** No funding. An AI assistant (Claude, Anthropic) helped design the study, "
                          "write the code and draft the text; the authors are responsible for the content. "
                          "Code, proof and results: https://github.com/Bhargavteja-9779/c_d_1.")
    add("acknowlegments", "**Disclosure of Interests.** The authors have no competing interests to declare that are "
                          "relevant to the content of this article.")
    return B


def number_citations(blocks):
    order = []

    def visit(m):
        nums = []
        for key in m.group(1).split(","):
            assert key in REFS, key
            if key not in order:
                order.append(key)
            nums.append(order.index(key) + 1)
        return "[" + ", ".join(map(str, sorted(nums))) + "]"

    pat = re.compile(r"(?<![\^_}A-Za-z\\])\{([a-z]+(?:,[a-z]+)*)\}")

    def sub(text):
        parts = re.split(r"(\$[^$]*\$)", text)                  # never touch mathematics
        return "".join(p if p.startswith("$") else pat.sub(visit, p) for p in parts)

    done = [(k, p if k in ("equation", "table", "figure") else sub(p)) for k, p in blocks]
    assert len(order) == len(REFS), sorted(set(REFS) - set(order))
    done.append(("refhead", "References"))
    done += [("referenceitem", REFS[k]) for k in order]
    return done


# ------------------------------------------------------------------ assembly inside the template
def render(markdowns):
    """Convert all text blocks at once with pandoc; one paragraph per block, maths as Word equations."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "blocks.docx")
        pypandoc.convert_text("\n\n".join(markdowns), "docx", format="markdown+tex_math_dollars-auto_identifiers",
                              outputfile=path)
        paras = [p._p for p in Document(path).paragraphs]
    assert len(paras) == len(markdowns), (len(paras), len(markdowns))
    out = []
    for p in paras:
        kids = []
        for child in p:
            if child.tag == qn("w:hyperlink"):
                kids += [copy.deepcopy(r) for r in child if r.tag == qn("w:r")]
            elif child.tag in (qn("w:r"), qn("m:oMath")):
                kids.append(copy.deepcopy(child))
            elif child.tag == qn("m:oMathPara"):
                kids += [copy.deepcopy(c) for c in child if c.tag == qn("m:oMath")]
        for k in kids:                                          # drop pandoc's own character styles
            for st in k.findall(f"{qn('w:rPr')}/{qn('w:rStyle')}"):
                st.getparent().remove(st)
        out.append(kids)
    return out


def run(text=None, tab=False, size=None):
    r = OxmlElement("w:r")
    if size:
        rpr = OxmlElement("w:rPr")
        for tag in ("w:sz", "w:szCs"):
            e = OxmlElement(tag)
            e.set(qn("w:val"), str(int(size * 2)))
            rpr.append(e)
        r.append(rpr)
    if tab:
        r.append(OxmlElement("w:tab"))
    if text:
        t = OxmlElement("w:t")
        t.text = text
        t.set(qn("xml:space"), "preserve")
        r.append(t)
    return r


def border(cell, **edges):
    tcpr = cell._tc.get_or_add_tcPr()
    box = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "bottom", "right"):
        if edge in edges:
            e = OxmlElement(f"w:{edge}")
            for k, v in (("val", "single"), ("sz", str(edges[edge])), ("space", "0"), ("color", "000000")):
                e.set(qn(f"w:{k}"), v)
            box.append(e)
    tcpr.append(box)


def add_table(doc, rows, widths):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    grid = t._tbl.tblGrid.findall(qn("w:gridCol"))
    for j, w in enumerate(widths):
        grid[j].set(qn("w:w"), str(int(w * 56.693)))
    mar = OxmlElement("w:tblCellMar")
    for side in ("left", "right"):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:w"), "40")
        e.set(qn("w:type"), "dxa")
        mar.append(e)
    look = t._tbl.tblPr.find(qn("w:tblLook"))              # Word requires the schema's element order
    look.addprevious(mar) if look is not None else t._tbl.tblPr.append(mar)
    for i, row in enumerate(rows):
        for j, text in enumerate(row):
            c = t.cell(i, j)
            c.width = Mm(widths[j])
            p = c.paragraphs[0]
            pf = p.paragraph_format
            pf.first_line_indent = 0
            pf.line_spacing = Pt(9.4)
            pf.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(text.strip("*"))
            r.font.size = Pt(9)
            r.bold = text.startswith("**")
            pf.keep_with_next = i < len(rows) - 1
            edges = {}
            if i == 0:
                edges = {"top": 12, "bottom": 6}
            if i == len(rows) - 1:
                edges["bottom"] = 12
            if row[0] == "Self-tuning fuzzy":          # thin rule between the baselines and our variants
                edges["top"] = 4
            if edges:
                border(c, **edges)


def set_header_text(section, old, new):
    for header in (section.header, section.even_page_header):
        for t in header._element.iter(qn("w:t")):
            if t.text and old in t.text:
                t.text = t.text.replace(old, new)


def draw_figures():
    os.makedirs(FIG, exist_ok=True)
    paths = {k: os.path.join(FIG, f"paper_{k}.png") for k in ("week", "architecture", "results")}
    res = os.path.join(ROOT, "results", "v3")
    paper_figures.week(paths["week"], pd.read_csv(os.path.join(res, "example_week.csv")),
                       json.load(open(os.path.join(res, "example_year.json"))))
    week = pd.read_csv(os.path.join(res, "example_week.csv"))
    paper_figures.architecture(paths["architecture"], json.load(open(os.path.join(res, "example_state.json"))), week)
    s = v3.us[v3.us.period == "test"].groupby(["method", "series"]).winkler.mean()
    changes = {}
    for m, name in (("FuzzCal", "vs. fixed-step"), ("AggQT", "vs. aggregated"), ("Betting", "vs. betting")):
        d = (s[ST] / s[m] - 1) * 100
        changes[f"{name}\n{int((d < 0).sum())} of {len(d)} better"] = d.to_numpy()
    g = v3.gef[(v3.gef.h == 24) & (v3.gef.method == PR) & (v3.gef.period == "test")]
    t = g.groupby(["weather", "series"])[["winkler", "ramp_coverage"]].mean()
    names = sorted(t.loc[0].index, key=lambda x: (x.split("_")[0], int(x.split("_")[1])))
    short = [("S" if x.startswith("solar") else "W") + x.split("_")[1] for x in names]
    score = [t.loc[w, "winkler"][names].to_numpy() for w in (0, 1)]
    large = [t.loc[w, "ramp_coverage"][names].to_numpy() * 100 for w in (0, 1)]
    paper_figures.results(paths["results"], changes, short, score, large)
    return paths


def build(path):
    figures = draw_figures()
    blocks = number_citations(content())
    md = [f"$$ {p} $$" if k == "equation" else p for k, p in blocks if k not in ("table", "figure")]
    rendered = iter(render(md))

    doc = Document(TEMPLATE)
    body = doc.element.body
    for child in list(body):
        if child.tag != qn("w:sectPr"):
            body.remove(child)
    for rid, rel in list(doc.part.rels.items()):               # the sample chart of the template
        if rel.reltype.endswith("/chart"):
            doc.part.drop_rel(rid)
    set_header_text(doc.sections[0], "Contribution Title (shortened if too long)", RUNNING)
    set_header_text(doc.sections[0], "F. Author and S. Author", " and ".join(WHO["authors"]))
    doc.core_properties.title = TITLE
    doc.core_properties.author = ", ".join(WHO["authors"])
    doc.core_properties.last_modified_by = ""

    doc.settings.odd_and_even_pages_header_footer = True      # authors on even pages, as LNCS sets them
    now = datetime.datetime.now(datetime.timezone.utc)
    doc.core_properties.created = doc.core_properties.modified = now
    doc.core_properties.revision = 1

    n_eq, after_table, previous = 0, False, None
    for kind, payload in blocks:
        previous, before = kind, previous
        if kind == "table":
            add_table(doc, *payload)
            after_table = True
            continue
        if kind == "figure":
            p = doc.add_paragraph(style="p1a")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pf = p.paragraph_format
            pf.keep_with_next, pf.space_before, pf.line_spacing = True, Pt(4), 1.0
            pf.first_line_indent = pf.left_indent = 0
            shape = p.add_run().add_picture(figures[payload], width=Mm(122))
            shape._inline.docPr.set("descr", {"week": "One week of 90 % intervals on three US grids",
                                              "architecture": "Architecture of the calibrator",
                                              "results": "Main results on US and Australian data"}[payload])
            after_table = False
            continue
        kids = next(rendered)
        for k in kids:                                          # OMML allows m:nor or m:sty, not both
            for pr in k.iter(qn("m:rPr")):
                if pr.find(qn("m:nor")) is not None:
                    for sty in pr.findall(qn("m:sty")):
                        pr.remove(sty)
        style = {"p": "Normal", "refhead": "heading1"}.get(kind, kind)
        p = doc.add_paragraph(style=style)
        if kind == "p1a" and payload.startswith("**Proposition"):
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.keep_with_next = True
        if after_table and kind in ("p1a", "p"):
            p.paragraph_format.space_before = Pt(8)
        after_table = False
        if kind == "heading2" and before == "heading1":
            p.paragraph_format.space_before = 0
        if kind == "abstract":
            p.paragraph_format.first_line_indent = 0
            p.paragraph_format.space_after = 0
        if kind == "figurecaption":
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        if kind == "address" and payload.startswith("Corresponding author"):
            text, email = payload.rsplit(" ", 1)
            p.add_run(text + " ")
            p.add_run(email, style="e-mail")
            continue
        if kind == "equation":
            n_eq += 1
            p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(4)
            p._p.append(run(tab=True))
            for k in kids:
                p._p.append(k)
            p._p.append(run(tab=True))
            p._p.append(run(f"({n_eq})"))
            continue
        if kind == "refhead":                                  # unnumbered, as in the template
            num = p._p.get_or_add_pPr().get_or_add_numPr()
            num.get_or_add_ilvl().val = 0
            num.get_or_add_numId().val = 0
        for k in kids:
            p._p.append(k)
    doc.save(path)


MATH_10PT = """<?xml version="1.0" encoding="UTF-8"?>
<oor:items xmlns:oor="http://openoffice.org/2001/registry" xmlns:xs="http://www.w3.org/2001/XMLSchema"
 xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
<item oor:path="/org.openoffice.Office.Math/StandardFormat">
<prop oor:name="BaseSize" oor:op="fuse"><value>10</value></prop></item>
</oor:items>
"""


def main():
    os.makedirs(OUT, exist_ok=True)
    docx = os.path.join(OUT, "SAGAR2027_paper.docx")
    build(docx)
    soffice = shutil.which("soffice")
    if soffice:
        with tempfile.TemporaryDirectory() as profile:   # LibreOffice sets equations in 12 pt unless told otherwise
            os.makedirs(os.path.join(profile, "user"))
            with open(os.path.join(profile, "user", "registrymodifications.xcu"), "w", encoding="utf-8") as f:
                f.write(MATH_10PT)
            subprocess.run([soffice, "-env:UserInstallation=file://" + profile, "--headless", "--convert-to", "pdf",
                            "--outdir", OUT, docx], check=True, capture_output=True)
    letter = Document()
    for t in ["To the Programme Committee, SAGAR2027", f"We submit the manuscript \"{TITLE}\" for consideration.",
              "The paper studies a fuzzy calibrator that turns any point forecast into prediction intervals and learns "
              f"its own step size online under feedback delay. On {N_US} US load, wind and solar series that played no "
              "part in its design, it improved the interval score over three pre-specified alternatives (median "
              f"{abs(r1['median']):.1f} to {abs(r2['median']):.1f} %). A correction layer made coverage more even across "
              "conditions at some cost in score, and weather forecasts mattered much more than the choice of "
              "calibrator. The paper states these limits openly. The work fits the conference theme of soft computing "
              "applications in smart grids and renewable energy.",
              "The work is original, is not under consideration elsewhere, and both authors approve the submission. The "
              "authors received no specific funding and have no competing interests. Use of an AI assistant is declared "
              "in the manuscript.",
              "Sincerely,", WHO["corresponding_name"] + " (corresponding author)", WHO["affiliation"],
              WHO["corresponding_email"], "On behalf of " + " and ".join(WHO["authors"])]:
        letter.add_paragraph(t)
    letter.save(os.path.join(OUT, "cover_letter.docx"))
    print("written", docx)


if __name__ == "__main__":
    main()
