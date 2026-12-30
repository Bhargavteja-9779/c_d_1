"""Six-page version of the v3 paper inside the conference template (Springer LNCS style).

Author details are read from code/data/authors.json (not committed: the repository is public), else placeholders
are printed. The template is not redistributed: put it at code/data/template.docx or set TEMPLATE_DOCX.
All reported numbers come from build_manuscript_v3 / v2, which read ../results.
"""
import copy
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
TITLE = ("Self-Tuning Takagi–Sugeno Calibration of Prediction Intervals for Load, Wind and Solar Forecasting")
RUNNING = "Self-Tuning Fuzzy Calibration of Prediction Intervals"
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
    "hong": "Hong, T., Fan, S.: Probabilistic electric load forecasting: a tutorial review. Int. J. Forecast. **32**(3), "
            "914–938 (2016)",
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
    conf = pd.read_csv(os.path.join(ROOT, "results", "v2", "confirmation_raw.csv"))
    conf = conf[conf.seed == conf.seed.min()]
    eu19 = conf[conf.period == "test2019"]
    ridge = v3.ridge[v3.ridge.period == "test"]
    gef = v3.gef[(v3.gef.period == "test") & (v3.gef.h == 24)]
    g0 = gef[gef.weather == 0]
    p0 = stats.wilcoxon(*[g0[g0.method == m].groupby("series").winkler.mean() for m in (PR, ST)]).pvalue
    return {
        "scp_us": us[us.method == "SCP"].coverage.mean() * 100,
        "scp_eu": eu19[eu19.method == "SCP"].coverage.mean() * 100,
        "aci_us": per_series(us, ST, "ACI"), "aci_eu": per_series(eu19, ST, "ACI"),
        "ridge_fuzz": per_series(ridge, ST, "FuzzCal"),
        "shared": per_series(eu19, ST, "TSK-agg-global"),
        "inputs": per_series(us, "v3-inputs-only", ST), "layer": per_series(us, "v3-correction-only", ST),
        "h1": per_series(us[us.h == 1], PR, ST), "h24": per_series(us[us.h == 24], PR, ST),
        "noweather": per_series(g0, PR, ST), "noweather_p": p0,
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
        "Grid planning needs not only a forecast of load, wind and solar power but an honest error band around it. A "
        f"band calibrated once goes stale: aimed at 90 % of hours, it covered {F['scp_us']:.0f} % in our US test. We "
        "study a Takagi–Sugeno fuzzy calibrator that learns its step size online by weighting eight of them, with an "
        f"optional fuzzy correction layer. On {N_US} unseen US series, self-tuning lowered the interval score (lower is "
        f"better) by a median {abs(r1['median']):.1f} % against a fixed-step fuzzy calibrator, {abs(r2['median']):.1f} % "
        f"against an aggregated tracker and {abs(r3['median']):.1f} % against parameter-free betting. Its coverage was "
        "less even across operating conditions than the fixed-step calibrator's; the correction layer restored evenness "
        f"at about {cost:.0f} % cost in score. On {N_AU} Australian sites, weather forecasts lowered the day-ahead score "
        f"by {abs(v3.wx['winkler']['median']):.0f} %, far more than any change of calibrator. Large sudden changes "
        "remain poorly covered, and the fuzzy partition itself adds little.")
    assert len(abstract.split()) <= 250, len(abstract.split())
    add("abstract", "**Abstract.** " + abstract)
    add("keywords", "**Keywords:** Conformal Prediction, Takagi–Sugeno Fuzzy System, Online Learning, Probabilistic "
                    "Forecasting, Smart Grid.")

    add("heading1", "Introduction")
    add("p1a", "A grid operator needs a load, wind or solar forecast and also a measure of how wrong it may be, and "
               "power-system planning increasingly relies on such probabilistic forecasts {hong,gefcom}. A 90 % "
               "prediction interval should contain the outcome nine times in ten and be narrow; the interval (Winkler) "
               "score measures both, as width plus 20 times the distance by which the outcome falls outside {gneiting}. "
               "A *calibrator* is a light layer on any point forecaster that sets this interval. Adaptive conformal "
               "inference (ACI) {aci} and quantile tracking {pid} move it after each outcome, in their basic form with a "
               "preset step size and one threshold for all conditions.")
    add("p", "Step sizes can be aggregated online {zaffran,dtaci}, as done for load quantiles under delay {devil}, or "
             "removed by betting {podkopaev,bharti}. Group-weighted updates (GCACI) give coverage over overlapping groups "
             "{gcaci}, and Takagi–Sugeno rules {ts} have built prediction intervals for load, wind and solar in "
             "microgrids {saez}. We add (i) a Takagi–Sugeno calibrator that carries step-size aggregation into fuzzy "
             f"rules, with a correction layer; (ii) tests with criteria fixed in advance on {N_EU + N_US} unused series "
             f"and {N_AU} sites with weather forecasts; and (iii) an account of what does not help. We claim no new "
             "conformal principle.")
    add("figure", "week")
    add("figurecaption", "**Fig. 1.** Day-ahead 90 % intervals, 3–9 April 2023, for the largest US load, solar and wind "
                         "series (rule fixed before plotting). Solar nights are not scored; no US weather data are used.")

    add("heading1", "Method")
    add("heading2", "Fuzzy Rules and Self-Tuning")
    add("p1a", "Fig. 2 shows the method. Let $y_t$ be load or generation at hour $t$, divided by its training 99.5th "
               "percentile, $\\hat y_t$ a forecast issued at $t-h$, and $s_t = y_t - \\hat y_t$; only $s_i$ with "
               "$i \\le t-h$ are available. Target miscoverage is 0.1, so each tail has $a = 0.05$; we describe the "
               "upper one (the lower uses $-s_t$). Rules use the forecast level $z_1 = \\hat y_t$ and the recent error "
               "size $z_2$, the mean absolute residual of the last 24 observed hours. Three triangular sets per input, "
               "at the 10th, 50th and 90th percentiles of an initialisation period, give nine rules with firing "
               "strengths $\\phi_{r,t}$ summing to one. Rule $r$ outputs $\\theta_r^\\top x_t$, with "
               "$x_t = (1, \\tilde z_1, \\tilde z_2)$ standardised and clipped to $\\pm 3$. Eight experts use step sizes "
               "$\\eta_k$ of 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2 and 0.4 times $\\sigma_0$, the standard deviation "
               "of the initialisation residuals, and start from their 95th percentile as intercept and zero slopes. "
               "Each takes a pinball-loss gradient step on its own misses $e_i^{(k)}$:")
    add("equation", "\\theta_r^{(k)} \\leftarrow \\theta_r^{(k)} + \\eta_k (e_i^{(k)} - a) \\phi_{r,i} x_i")
    add("p1a", "Each rule keeps expert weights $w_{r,k}$, updated by exponential weighting (rate "
               f"{v2.beta:g}) of each expert's firing-weighted pinball loss in units of $\\sigma_0$, with a fixed share "
               f"of {v2.share:g} {{herbster}}. The output of this *self-tuning* calibrator is")
    add("equation", "\\tilde q_t = \\sum_r \\phi_{r,t} \\sum_k w_{r,k} \\theta_r^{(k) \\top} x_t")
    add("heading2", "Correction Layer")
    add("p1a", "The *full* method adds two inputs to $x_t$, the last three-hour change $y_{t-h} - y_{t-h-3}$ and the "
               "forecast ramp $\\hat y_t - y_{t-h}$, and adds a zero-order fuzzy correction to the clipped output:")
    add("equation", "q_t = \\text{clip}(\\tilde q_t, -M, M) + \\sum_r \\phi_{r,t} c_r, \\quad "
                    "c_r \\leftarrow c_r + \\eta_c (e_i - a) \\phi_{r,i}")
    add("p1a", "Here $M$ is twice the largest absolute initialisation residual, $e_i$ marks a miss of the *final* offset "
               f"$q_i$, $c_r$ starts at zero and $\\eta_c = {v3.SEL['eta_c']:g} \\sigma_0$. The interval is "
               "$[\\hat y_t - q_t^{lo}, \\hat y_t + q_t^{up}]$, with crossed bounds set to their midpoint and bounds "
               "floored at zero. The layer keeps a delayed-feedback analogue of known group-conditional coverage "
               "guarantees {gcaci} (proof in the repository); it is asymptotic and certifies no numerical "
               "coverage at our sample sizes.")
    add("figure", "architecture")
    add("figurecaption", "**Fig. 2.** Architecture (inner plots schematic). Stage 4 and two change-rate inputs turn the "
                         "*self-tuning* calibrator into the *full* method.")

    add("heading1", "Experimental Design")
    add("p1a", f"Europe: national hourly series from Open Power System Data {{opsd}}; self-tuning was designed on "
               f"{v2.N_DEV} series up to 2018 and tested on {N_EU} others (2019; 2020 as a shift period). United States: "
               f"EIA-930 {{eia}}, {v3.UC['load']} load, {v3.UC['wind']} wind and {v3.UC['solar']} solar series at least "
               "99 % complete; training 2019–2020, initialisation 2021, run-in 2022, test 2023, later period 2024. "
               f"Australia: {N_AU} wind and solar sites of GEFCom2014 {{gefcom}} with ECMWF forecasts. Horizons are 1 h "
               "and 24 h; the forecaster is LightGBM {lgbm} (ridge as a check on the US), with weather only where stated.")
    add("p", f"The added inputs and $\\eta_c$ were chosen on {v3.SEL['n_series']} European series up to 2018. "
             "Protocols were committed to a public repository before each test (a time stamp, not an independent "
             "registry; the last study's scripts came with its results). US tests were Holm-corrected; “more even” "
             "required a significantly lower coverage gap at no more than +1 % in median score. Deviations: the betting "
             "baseline was interleaved under delay (one tuning grid widened), and two unscored months of Australian "
             f"solar data were restored (weather effect −29.4 to −{abs(v3.wx['winkler']['median']):.1f} %).")
    add("p", "Baselines, with settings carried over from Europe: split conformal prediction (one fixed margin), a "
             "context-kernel variant {guan}, ACI {aci}, quantile {pid} and linear trackers, a self-tuned linear "
             "calibrator without rules, zero-order fixed-step fuzzy GCACI {gcaci}, and our adaptations of an aggregated "
             "tracker {dtaci} and of betting {bharti}. The *regime gap* is the count-weighted mean deviation from 90 % "
             "coverage over nine regimes of $(z_1, z_2)$, which favours methods using these inputs; the *hour–month gap* "
             "uses hours and months. *Large changes* are the 10 % of hours with the largest $\\left| y_t - y_{t-h} "
             "\\right|$. Europe uses five seeds, the others one; tests are Wilcoxon signed-rank over series.")

    add("heading1", "Results")
    add("heading2", "Self-Tuning on Unseen Data")
    add("p1a", f"Fixed margins (split conformal), aimed at 90 %, covered {F['scp_us']:.1f} % in the US in 2023 and "
               f"{F['scp_eu']:.1f} % in Europe in 2019. On US 2023, self-tuning lowered the score against the "
               f"fixed-step, aggregated and betting calibrators by a median {abs(r1['median']):.1f}, "
               f"{abs(r2['median']):.1f} and {abs(r3['median']):.1f} % (better on {wins[0]}, {wins[1]} and {wins[2]} of "
               f"{N_US} series; Holm $p < 0.001$; Fig. 3a). The gains were {later[0]:.1f}, {later[1]:.1f} and "
               f"{later[2]:.1f} % on US 2024, {abs(eu[0]['median_rel_percent']):.1f}, "
               f"{abs(eu[1]['median_rel_percent']):.1f} and {abs(eu[2]['median_rel_percent']):.1f} % in Europe in 2019 "
               f"({eu[0]['wins']}, {eu[1]['wins']} and {eu[2]['wins']} of {N_EU}), and {eu20[0]:.1f}, {eu20[1]:.1f} and "
               f"{eu20[2]:.1f} % in 2020. As secondary comparisons, it beat ACI on every unseen series in both regions "
               f"(median {abs(F['aci_us'][0]):.1f} % in the US), and with a ridge forecaster it still beat the "
               f"fixed-step calibrator by {abs(F['ridge_fuzz'][0]):.1f} % ({F['ridge_fuzz'][1]} of {N_US}).")
    add("p", f"The gain comes from learned aggregation: in Europe it improved on a plain average of the experts by "
             f"{avg:.1f} % and on a fixed step of the same first-order model by {fixed:.1f} % (the zero-order "
             "calibrator also differs in model order). Two ingredients matter little: separate expert weights per rule "
             f"were no better than one shared set ({abs(F['shared'][0]):.2f} % in Europe), and a self-tuned linear "
             f"calibrator without rules was not distinguishable in Europe ({abs(v3.al['median_rel_percent']):.2f} %) "
             f"and only {abs(v3.al_us[0]):.2f} % behind in the US.")

    add("heading2", "Correction Layer and Added Inputs")
    add("p1a", f"Self-tuning has a weakness: its regime gap (Table 1) exceeds that of the fixed-step calibrator. The "
               f"full method met the evenness criterion, lowering the gap on {n2['wins']} of {N_US} series. Its "
               f"correction layer evens coverage but raises the score by {us_cost:.1f} %; the two added inputs lower it "
               f"by {abs(F['inputs'][0]):.1f} %. Together they gain {abs(n1['median']):.2f} % over self-tuning "
               f"($p = {n1['p']:.2f}$), but on only {n1['wins']} series, with a 95 % interval "
               f"[{n1['ci95'][0]:.1f}, +{n1['ci95'][1]:.1f}] that includes zero, and no gain with a ridge forecaster "
               f"(+{v3.ridge_score[0]:.2f} %, $p = {v3.ridge_score[3]:.2f}$). By horizon (a later breakdown), the full "
               f"method is {abs(F['h1'][0]):.1f} % better than self-tuning hour-ahead but {F['h24'][0]:.1f} % worse "
               f"day-ahead. The fixed-step calibrator is nearly as even and far cheaper ({v3.timing['FuzzCal']:.0f} "
               f"against {v3.timing['v3']:.0f} µs per interval).")
    names = [("SCP", "Split conformal"), ("ACI", "ACI"), ("QT", "Quantile tracker"),
             ("KernelCP", "Context-kernel"), ("LinQT", "Linear tracker"),
             ("AggQT", "Aggregated tracker"), ("AggLin", "Aggregated linear"),
             ("Betting", "Betting"), ("FuzzCal", "Fixed-step fuzzy"), (ST, "Self-tuning fuzzy"),
             ("v3-inputs-only", "+ added inputs"), ("v3-correction-only", "+ correction layer"),
             (PR, "**Full (both)**")]
    rows = [["Method", "Cov. %", "Width", "Score", "Regime gap", "Hour–month gap", "Large-change cov. %"]]
    for m, name in names:
        rows.append([name, pct(U.coverage[m]), f(U.width[m], 3), f(U.winkler[m], 3), pct(U.gap_regime[m], 2),
                     pct(U.gap_hm[m], 2), pct(U.ramp_coverage[m])])
    add("heading2", "Weather, Large Changes and Shift")
    gain1 = [(1 - v3.day.loc[(k, 1, 1)].winkler / v3.day.loc[(k, 1, 0)].winkler) * 100 for k in ("wind", "solar")]
    wind1 = [v3.day.loc[("wind", 1, w)].ramp_coverage for w in (0, 1)]
    add("p1a", f"Weather forecasts lowered the day-ahead score at all {N_AU} sites (median "
               f"{abs(v3.wx['winkler']['median']):.1f} %, Fig. 3b), far more than any difference between calibrators. "
               f"With weather, the full method beat betting by {abs(v3.g_bt[0]):.1f} % but did not differ from the "
               f"fixed-step or self-tuning calibrators; without weather it was {F['noweather'][0]:.1f} % worse than "
               f"self-tuning ({F['noweather'][1]} of {N_AU} better, $p = {F['noweather_p']:.3f}$). Large-change "
               f"coverage rose by {min(v3.RAMP_GAIN.values()):.0f} to {max(v3.RAMP_GAIN.values()):.0f} points, depending "
               "on the calibrator (Fig. 3c: full method). Day-ahead, the full method covers large changes less well "
               f"than self-tuning at {v3.RAMP_VS[0][1]} of {N_AU} sites without weather (median "
               f"{abs(v3.RAMP_VS[0][0]):.1f} points) and at {v3.RAMP_VS[1][1]} with weather, which inflates its weather "
               f"gain. Hour-ahead, weather lowered the mean score by only {min(gain1):.0f}–{max(gain1):.0f} %, and "
               f"large wind changes were covered just {pct(wind1[0])} % of the time without it and {pct(wind1[1])} % "
               "with it.")
    add("tablecaption", f"**Table 1.** US 2023, means over {2 * N_US} tasks; nominal coverage 90 %, gaps in points.")
    add("table", rows, [34, 12, 12, 13, 15, 17, 19])

    add("figure", "results")
    add("figurecaption", "**Fig. 3.** (a) Self-tuning on each US series (bar: median). (b, c) Day-ahead results of the "
                         "full method at solar (S) and wind (W) sites in Australia.")
    add("p1a", f"With US forecast errors doubled from July 2023, the full method scores worse than self-tuning "
               f"({f(v3.UD.winkler[PR], 3)} against {f(v3.UD.winkler[ST], 3)}). No calibrator covers more than "
               f"{pct(ramp_max)} % of the largest US changes in 2023.")

    add("heading1", "Discussion and Conclusion")
    add("p1a", "For day-ahead use, weather information comes first. On top of a given forecaster, self-tuning needs no "
               "hand-picked step size and scored lower than the fixed-step, aggregated and betting calibrators on unseen "
               f"US and European series, at about {v3.timing['TSK-agg']:.0f} µs per interval. Use the full method "
               "hour-ahead or where even coverage matters, not where large day-ahead changes matter. Large changes stay "
               "under-covered, so these intervals should not be the only safeguard during ramps.")
    add("p", "Limitations: the coverage property is known and asymptotic; the US test has weak solar forecasts, no "
             "weather data and retrospectively revised values; Australian records are short and ECMWF dissemination "
             "delay is ignored; two baselines are our adaptations; series within a collection are not independent.")
    add("acknowlegments", "**Acknowledgments.** No specific funding. An AI assistant (Claude, Anthropic) helped design the "
                          "study, write the code and draft the manuscript; the authors take responsibility "
                          "for the content. "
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
            pf.line_spacing = Pt(9)
            pf.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(text.strip("*"))
            r.font.size = Pt(8 if len(rows[0]) > 5 else 8.5)
            r.bold = text.startswith("**")
            pf.keep_with_next = i < len(rows) - 1
            edges = {}
            if i == 0:
                edges = {"top": 12, "bottom": 6}
            if i == len(rows) - 1:
                edges["bottom"] = 12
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
    paper_figures.architecture(paths["architecture"])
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

    n_eq, after_table = 0, False
    for kind, payload in blocks:
        if kind == "table":
            add_table(doc, *payload)
            after_table = True
            continue
        if kind == "figure":
            p = doc.add_paragraph(style="p1a")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pf = p.paragraph_format
            pf.keep_with_next, pf.space_before, pf.line_spacing = True, Pt(4), 1.0
            shape = p.add_run().add_picture(figures[payload], width=Mm(114))
            shape._inline.docPr.set("descr", {"week": "One week of 90 % intervals on three US grids",
                                              "architecture": "Architecture of the calibrator",
                                              "results": "Main results on US and Australian data"}[payload])
            after_table = False
            continue
        kids = next(rendered)
        style = {"p": "Normal", "refhead": "heading1"}.get(kind, kind)
        p = doc.add_paragraph(style=style)
        if kind == "p1a" and payload.startswith("**Proposition"):
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.keep_with_next = True
        if after_table and kind in ("p1a", "p"):
            p.paragraph_format.space_before = Pt(8)
        after_table = False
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


def main():
    os.makedirs(OUT, exist_ok=True)
    docx = os.path.join(OUT, "SAGAR2027_paper.docx")
    build(docx)
    soffice = shutil.which("soffice")
    if soffice:
        subprocess.run([soffice, "--headless", "--convert-to", "pdf", "--outdir", OUT, docx], check=True,
                       capture_output=True)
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
