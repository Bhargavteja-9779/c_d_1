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

import pypandoc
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
    "hong": "Hong, T., Fan, S.: Probabilistic electric load forecasting: a tutorial review. Int. J. Forecast. **32**(3), "
            "914–938 (2016)",
    "gneiting": "Gneiting, T., Raftery, A.E.: Strictly proper scoring rules, prediction, and estimation. J. Am. Stat. "
                "Assoc. **102**(477), 359–378 (2007)",
    "aci": "Gibbs, I., Candès, E.: Adaptive conformal inference under distribution shift. In: Advances in Neural "
           "Information Processing Systems 34 (2021)",
    "pid": "Angelopoulos, A.N., Candès, E.J., Tibshirani, R.J.: Conformal PID control for time series prediction. In: "
           "Advances in Neural Information Processing Systems 36 (2023)",
    "zaffran": "Zaffran, M., Féron, O., Goude, Y., Josse, J., Dieuleveut, A.: Adaptive conformal predictions for time "
               "series. In: ICML 2022. PMLR, vol. 162, pp. 25834–25866 (2022)",
    "dtaci": "Gibbs, I., Candès, E.J.: Conformal inference for online prediction with arbitrary distribution shifts. "
             "J. Mach. Learn. Res. **25**(162), 1–36 (2024)",
    "herbster": "Herbster, M., Warmuth, M.K.: Tracking the best expert. Mach. Learn. **32**, 151–178 (1998)",
    "bharti": "Bharti, B., Pal, A., Teneggi, J., Sulam, J.: Parameter-free and group conditional online conformal "
              "prediction. arXiv:2606.00419 (2026)",
    "barber": "Barber, R.F., Candès, E.J., Ramdas, A., Tibshirani, R.J.: Conformal prediction beyond exchangeability. "
              "Ann. Stat. **51**(2), 816–845 (2023)",
    "bastani": "Bastani, O., Gupta, V., Jung, C., Noarov, G., Ramalingam, R., Roth, A.: Practical adversarial "
               "multivalid conformal prediction. arXiv:2206.01067 (2022)",
    "gcaci": "Ramalingam, R., Kiyani, S., Roth, A.: The relationship between no-regret learning and online conformal "
             "prediction. arXiv:2502.10947 (2025)",
    "equil": "Angelopoulos, A.N., Jordan, M.I., Tibshirani, R.J.: Gradient equilibrium in online learning: theory and "
             "applications. arXiv:2501.08330 (2025)",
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


# ------------------------------------------------------------------ text
def content():
    """List of (kind, payload). Citations are written {key} or {key,key}."""
    B = []

    def add(kind, *payload):
        B.append((kind, payload[0] if len(payload) == 1 else payload))

    cost, hm_st = v3.cost_vs_inputs, v3.hm_st
    ramp_max = U.ramp_coverage.drop("SCP").max()
    europe = {row[2]: row[6] for row in v2.abl_rows}                    # "Δ % (won)" by ingredient
    avg, fixed = (abs(float(europe[k].split()[0])) for k in ("Plain average", "Fixed step"))
    res_us, res_eu = v3.res_us, v3.res_eu

    add("papertitle", TITLE)
    add("author", " and ".join(WHO["authors"]))
    add("address", WHO["affiliation"])
    add("address", f"Corresponding author: {WHO['corresponding_name']}, {WHO['corresponding_email']}")
    abstract = (
        "Online calibrators turn point forecasts into prediction intervals but usually need a preset step size. We study "
        "a first-order Takagi–Sugeno fuzzy calibrator that learns its step size online, followed by a fuzzy correction "
        f"layer. On {N_US} unseen US load, wind and solar series, self-tuning lowered the interval score by a median "
        f"{abs(r1['median']):.1f} % against a fixed-step fuzzy calibrator, {abs(r2['median']):.1f} % against an "
        f"aggregated tracker and {abs(r3['median']):.1f} % against parameter-free betting. Its coverage was less even "
        f"across operating conditions; the correction layer restored evenness at about {cost:.0f} % cost in score, and "
        f"the net gain with two added inputs ({abs(n1['median']):.1f} %) vanished with another forecaster. On {N_AU} "
        f"Australian sites, weather forecasts lowered the day-ahead score by {abs(v3.wx['winkler']['median']):.0f} %, "
        "far more than any change of calibrator. Large changes remain poorly covered, and the fuzzy partition itself "
        "adds little.")
    assert len(abstract.split()) <= 250, len(abstract.split())
    add("abstract", "**Abstract.** " + abstract)
    add("keywords", "**Keywords:** Conformal Prediction, Takagi–Sugeno Fuzzy System, Online Learning, Probabilistic "
                    "Forecasting, Smart Grid.")

    add("heading1", "Introduction")
    add("p1a", "Reserve and storage decisions depend on how uncertain load, wind and solar forecasts are {hong}. A good "
               "prediction interval covers the outcome with the stated probability and is narrow, which the interval "
               "(Winkler) score rewards {gneiting}. Calibrators such as adaptive conformal inference (ACI) {aci} "
               "and quantile tracking {pid} correct a forecaster after every miss, but with a preset step size and one "
               "threshold for all conditions.")
    add("p", "Step sizes can be aggregated online {zaffran,dtaci,herbster} or removed by betting {bharti}, and weighted "
             "methods handle non-exchangeable errors {barber}. Group-weighted updates (GCACI) give coverage over "
             "overlapping groups {bastani,gcaci}, as does online correction of black-box predictions {equil}. Fuzzy rules "
             "{ts} describe operating conditions readably {saez}. We add (i) per-rule aggregation of step sizes in a "
             "Takagi–Sugeno calibrator under delayed feedback, with a fuzzy correction layer; (ii) tests with criteria "
             f"fixed in advance on {N_EU + N_US} unused series and {N_AU} sites with weather forecasts; and (iii) an "
             "account of what does not help. We claim no new conformal principle.")

    add("heading1", "Method")
    add("heading2", "Fuzzy Rules and Self-Tuning")
    add("p1a", "Fig. 1 shows the method. Let $y_t$ be the normalised load or generation at hour $t$, $\\hat y_t$ a forecast issued at $t-h$, and "
               "$s_t = y_t - \\hat y_t$; only $s_i$ with $i \\le t-h$ are available. Target miscoverage is 0.1, so each "
               "tail has $a = 0.05$; we describe the upper one (the lower uses $-s_t$). Rules use the forecast level "
               "$z_1 = \\hat y_t$ and the recent error size $z_2$, the mean absolute residual of the last 24 observed "
               "hours. Three triangular sets per input, at the 10th, 50th and 90th percentiles of an initialisation "
               "period, give nine rules with firing strengths $\\phi_{r,t}$ summing to one. Rule $r$ outputs "
               "$\\theta_r^\\top x_t$, with $x_t = (1, \\tilde z_1, \\tilde z_2)$ standardised and clipped to "
               "$\\pm 3$. Eight experts use step sizes $\\eta_k$ of 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2 and 0.4 "
               "times $\\sigma_0$, the standard deviation of the initialisation residuals. Each takes a pinball-loss "
               "gradient step on its own misses $e_i^{(k)}$:")
    add("equation", "\\theta_r^{(k)} \\leftarrow \\theta_r^{(k)} + \\eta_k (e_i^{(k)} - a) \\phi_{r,i} x_i")
    add("p1a", "Each rule keeps its own expert weights $w_{r,k}$, updated by exponential weighting of the "
               f"firing-weighted pinball loss (rate {v2.beta:g}) with a fixed share of {v2.share:g} {{herbster}}. The "
               "output of this *self-tuning* calibrator is")
    add("equation", "\\tilde q_t = \\sum_r \\phi_{r,t} \\sum_k w_{r,k} \\theta_r^{(k) \\top} x_t")
    add("heading2", "Correction Layer")
    add("p1a", "The *full* method adds two inputs to $x_t$, the last three-hour change $y_{t-h} - y_{t-h-3}$ and the "
               "forecast ramp $\\hat y_t - y_{t-h}$, and adds a zero-order fuzzy correction to the clipped output:")
    add("equation", "q_t = \\text{clip}(\\tilde q_t, -M, M) + \\sum_r \\phi_{r,t} c_r, \\quad "
                    "c_r \\leftarrow c_r + \\eta_c (e_i - a) \\phi_{r,i}")
    add("p1a", "Here $M$ is twice the largest absolute initialisation residual, $e_i$ marks a miss of the *final* offset "
               f"$q_i$, $c_r$ starts at zero and $\\eta_c = {v3.SEL['eta_c']:g} \\sigma_0$. The interval is "
               "$[\\hat y_t - q_t^{lo}, \\hat y_t + q_t^{up}]$, with crossed bounds set to their midpoint and bounds "
               "floored at zero.")
    add("p1a", "**Proposition 1.** If $\\left| s_i \\right| \\le B$ and $\\eta_c > 0$, then after $T$ delayed updates "
               "every rule $r$ satisfies, whatever produced $\\tilde q$,")
    add("equation", "\\left| \\sum_{i=1}^{T} \\phi_{r,i} (e_i - a) \\right| \\le "
                    "\\frac{\\sqrt{T (2 \\eta_c (B+M) + (2h-1) \\eta_c^2)}}{\\eta_c}")
    add("p1a", "*Proof sketch.* With $g_i = e_i - a$, expand $\\lVert c_i + \\eta_c g_i \\phi_i \\rVert^2$. The "
               "issued correction $p_i$ and $\\phi_i^\\top c_i$ differ by at most $h-1$ updates, and $g_i p_i \\le B+M$, "
               "so each step adds at most $2 \\eta_c (B+M) + (2h-1) \\eta_c^2$; use $c_{T+1} = \\eta_c \\sum_i g_i "
               "\\phi_i$. □ This known guarantee {bastani,gcaci} certifies no numerical coverage at our sample sizes.")

    add("figure", "architecture")
    add("figurecaption", "**Fig. 1.** Architecture (inner plots schematic). Stage 4 and two extra inputs turn the "
                         "*self-tuning* calibrator into the *full* method.")
    add("heading1", "Experimental Design")
    add("p1a", f"Europe: hourly national series from Open Power System Data {{opsd}}; self-tuning was designed on "
               f"{v2.N_DEV} series with data up to 2018 and tested on {N_EU} others (2019, and 2020 as a shift period). United States: "
               f"EIA-930 {{eia}}, with {v3.UC['load']} load, {v3.UC['wind']} wind and {v3.UC['solar']} solar series at "
               "least 99 % complete; 2019–2020 train, 2021 initialises, 2022 runs in, 2023 tests and 2024 is a later "
               f"period. Australia: {N_AU} wind and solar sites of GEFCom2014 {{gefcom}} with ECMWF forecasts. Horizons "
               "are 1 h and 24 h; the forecaster is LightGBM {lgbm}, with weather inputs only where stated.")
    add("p", f"The added inputs and $\\eta_c$ were chosen on {v3.SEL['n_series']} European series up to 2018. "
             "Protocols were committed to a public repository before each test (a time stamp, not an independent "
             "registry; the last study's evaluation scripts came with its results). US tests were Holm-corrected over "
             "five comparisons; “more even” required a significantly lower coverage gap at no more than +1 % in median "
             "score. Two changes followed a protocol: the delay-unstable betting baseline was interleaved (and one "
             "tuning grid widened), and a code audit found two months of Australian solar data unscored; the fix moved "
             f"the weather effect from −29.4 % to −{abs(v3.wx['winkler']['median']):.1f} %.")
    add("p", "Baselines: split conformal prediction, a context-kernel variant {barber}, ACI {aci}, quantile {pid} and "
             "linear {equil} trackers, a self-tuned linear calibrator without rules, fixed-step fuzzy GCACI {gcaci}, and "
             "our adaptations of an aggregated tracker {dtaci} and of betting {bharti}, all with settings carried over "
             "from Europe. Europe uses five seeds, the others one. The *regime gap* is the deviation from 90 % coverage "
             "over nine regimes of $(z_1, z_2)$, which favours methods using these inputs; the *hour–month gap* uses "
             "hours and months instead. *Large-change coverage* refers to the 10 % of hours with the largest changes. "
             "Tests are Wilcoxon signed-rank over series, Holm-corrected.")

    add("heading1", "Results")
    add("heading2", "Self-Tuning on Unseen Data")
    later = [abs(v3.later[m]["median"]) for m in ("FuzzCal", "AggQT", "Betting")]
    eu = [v2.cmp(m) for m in ("FuzzCal", "AggQT", "Betting")]
    eu20 = [abs(v2.cmp(m, "shift2020")["median_rel_percent"]) for m in ("FuzzCal", "AggQT", "Betting")]
    add("p1a", "All pre-specified comparisons favour self-tuning (Holm $p < 0.001$; Fig. 2a for the US). Against the "
               f"fixed-step, aggregated and betting calibrators, the median gains were {later[0]:.1f}, {later[1]:.1f} and "
               f"{later[2]:.1f} % on US 2024, and {abs(eu[0]['median_rel_percent']):.1f}, "
               f"{abs(eu[1]['median_rel_percent']):.1f} and {abs(eu[2]['median_rel_percent']):.1f} % on the European "
               f"series of 2019 (better on {eu[0]['wins']}, {eu[1]['wins']} and {eu[2]['wins']} of {N_EU}; in 2020, {eu20[0]:.1f}, {eu20[1]:.1f} and {eu20[2]:.1f} %). In Europe it "
               "also improved on a plain average of the experts and on one fixed step by "
               f"{avg:.1f} % and {fixed:.1f} %, so the gain comes from learned aggregation. The fuzzy partition matters "
               "little: a self-tuned linear calibrator was not distinguishable in Europe "
               f"({abs(v3.al['median_rel_percent']):.2f} %), and on US series the fuzzy version was better by only "
               f"{abs(v3.al_us[0]):.2f} %.")

    add("heading2", "Correction Layer and Added Inputs")
    names = [("SCP", "Split conformal"), ("ACI", "ACI"), ("QT", "Quantile tracker"),
             ("AggQT", "Aggregated tracker"), ("AggLin", "Aggregated linear"),
             ("Betting", "Betting"), ("FuzzCal", "Fixed-step fuzzy"), (ST, "Self-tuning fuzzy"),
             ("v3-inputs-only", "+ added inputs"), ("v3-correction-only", "+ correction layer"),
             (PR, "**Full (both)**")]
    rows = [["Method", "Cov. %", "Width", "Score", "Regime gap", "Hour–month gap", "Large-change cov. %"]]
    for m, name in names:
        rows.append([name, pct(U.coverage[m]), f(U.width[m], 3), f(U.winkler[m], 3), pct(U.gap_regime[m], 2),
                     pct(U.gap_hm[m], 2), pct(U.ramp_coverage[m])])
    add("p1a", f"Self-tuning has a weakness: its regime gap (Table 1) exceeds that of the fixed-step calibrator. The "
               f"full method met the evenness criterion, lowering the gap on {n2['wins']} of {N_US} series. The added "
               f"inputs lower the score, while the layer gives the evenness and costs {cost:.1f} %. Their net gain over "
               f"self-tuning, {abs(n1['median']):.2f} % ($p = {n1['p']:.2f}$), is weak: it holds on only {n1['wins']} "
               f"series, its 95 % interval [{n1['ci95'][0]:.1f}, +{n1['ci95'][1]:.1f}] includes zero, and it disappears "
               f"with a ridge forecaster (+{v3.ridge_score[0]:.2f} %, $p = {v3.ridge_score[3]:.2f}$), which is far "
               "better than LightGBM for solar. The fixed-step calibrator is nearly as even as the full method and much "
               f"cheaper ({v3.timing['FuzzCal']:.0f} against {v3.timing['v3']:.0f} µs per interval). Context-kernel "
               f"prediction and a linear tracker scored {f(U.winkler['KernelCP'], 3)} and {f(U.winkler['LinQT'], 3)}.")
    add("heading2", "Weather, Large Changes and Shift")
    gain1 = [(1 - v3.day.loc[(k, 1, 1)].winkler / v3.day.loc[(k, 1, 0)].winkler) * 100 for k in ("wind", "solar")]
    wind1 = [v3.day.loc[("wind", 1, w)].ramp_coverage for w in (0, 1)]
    add("p1a", f"Weather forecasts lowered the day-ahead score at all {N_AU} sites (median "
               f"{abs(v3.wx['winkler']['median']):.1f} %, Fig. 2b), far more than any difference between calibrators. "
               f"With weather, the full method beat betting by {abs(v3.g_bt[0]):.1f} % but did not differ from the "
               "fixed-step or self-tuning calibrators. Large-change coverage rose by "
               f"{min(v3.RAMP_GAIN.values()):.0f} to {max(v3.RAMP_GAIN.values()):.0f} points, depending on the online "
               "calibrator (Fig. 2c: full method). Here the full method is not best: day-ahead, it covers large changes "
               f"less well than self-tuning at {v3.RAMP_VS[0][1]} of {N_AU} sites without weather (median "
               f"{abs(v3.RAMP_VS[0][0]):.1f} points lower) and at {v3.RAMP_VS[1][1]} with weather, which inflates its "
               "weather gain. "
               f"Hour-ahead, weather lowered the mean score by only {min(gain1):.0f}–{max(gain1):.0f} %, and large wind "
               f"changes were covered just {pct(wind1[0])} % of the time without it and {pct(wind1[1])} % with it.")
    add("tablecaption", f"**Table 1.** US 2023, means over {2 * N_US} tasks; nominal coverage 90 %, gaps in points.")
    add("table", rows, [34, 12, 12, 13, 15, 17, 19])

    add("figure", "results")
    add("figurecaption", "**Fig. 2.** (a) Self-tuning on each US series (bar: median). (b, c) Full method at solar "
                         "(S) and wind (W) sites in Australia.")
    add("p1a", f"With US forecast errors doubled from July 2023, the full method scores worse than self-tuning "
               f"({f(v3.UD.winkler[PR], 3)} against {f(v3.UD.winkler[ST], 3)}), and no calibrator covers more than "
               f"{pct(ramp_max)} % of the largest US changes. Counting width plus $R$ times the mean shortfall as a "
               f"reserve-equivalent quantity (not a cost), at $R = 20$ the full method needs "
               f"{v3.save_pct(res_us, 20, 'ACI', PR):.0f} % less than ACI and "
               f"{v3.save_pct(res_us, 20, ST, PR):.1f} % less than self-tuning; without correction it needs less still, "
               "and at $R = 50$ self-tuning is slightly cheaper than the full method.")

    add("heading1", "Discussion and Conclusion")
    add("p1a", "Weather information should come first. Self-tuning removes the step-size choice; add the correction "
               "layer where even coverage matters more than score, but not where large day-ahead changes matter. "
               "A self-tuned linear calibrator is a simpler alternative.")
    add("p", "Limitations: the coverage property is known and asymptotic; the correction stage gains little in score; "
             "the US test has weak solar forecasts, no weather data and retrospectively revised values; Australian "
             "records are short and ECMWF dissemination delay is ignored; two baselines are our adaptations; series within "
             "a collection are not independent.")
    add("acknowlegments", "**Acknowledgments.** This research received no specific funding. An AI assistant (Claude, "
                          "Anthropic) helped design the study, write and run the code, and draft the "
                          "manuscript; the authors reviewed the content and take responsibility for it. "
                          "Code, protocols and results: https://github.com/Bhargavteja-9779/c_d_1.")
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
            pf.line_spacing = Pt(9.5)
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
    paths = {k: os.path.join(FIG, f"paper_{k}.png") for k in ("architecture", "results")}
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
            shape._inline.docPr.set("descr", {"architecture": "Architecture of the calibrator",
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
