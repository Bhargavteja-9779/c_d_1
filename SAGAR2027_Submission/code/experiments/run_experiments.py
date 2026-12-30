"""All experiments. Every number reported in the paper is produced by this file."""
import json
import os
import sys
import time
from multiprocessing import Pool

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np
import pandas as pd

CODE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, CODE)
from src.data.loader import load_series                                      # noqa: E402
from src.evaluation.metrics import summarise, winkler                        # noqa: E402
from src.models import calibrators as C                                      # noqa: E402
from src.training import pipeline as P                                       # noqa: E402

G = {}


def _init(cfg, raw, cache=None):
    G["cfg"], G["raw"], G["cache"] = cfg, raw, cache or {}


def tasks(cfg):
    return [(f"{kind}_{cc}", h) for kind, m in cfg["series"].items() for cc in m for h in cfg["horizons"]]


def periods(d):
    return {"tune2018": (d["i_init"], d["i_tune"]), "test2019": (d["i_tune"], d["i_test"]),
            "shift2020": (d["i_test"], len(d["y"]))}


def score(d, lo, hi, period, alpha=None):
    i0, i1 = periods(d)[period]
    n = len(lo)
    mask = P.eval_mask(d, i0, i1)[:n]
    strata = {k: v[:n] for k, v in d["strata"].items()}
    return summarise(d["y"][:n], lo, hi, alpha or G["cfg"]["alpha"], strata, mask)


def all_specs():
    return {**P.METHODS, **P.ABLATIONS}


# ---------------------------------------------------------------- stage 1: tuning on 2018 only
def tune_task(task):
    cfg, raw = G["cfg"], G["raw"]
    name, h = task
    d = P.prepare(raw, name, h, cfg, seed=cfg["seeds"][0], quantiles=True)
    rows = []
    for method, spec in all_specs().items():
        grid = cfg["grids"][spec[1]] if spec[1] else [None]
        for k, param in enumerate(grid):
            old = G["cache"].get((name, h, method, param))
            if old is not None:                      # --resume: reuse an identical tuning run
                rows.append(dict(old, k=k))
                continue
            lo, hi = P.intervals(d, method, param, cfg, end=d["i_tune"])
            r = score(d, lo, hi, "tune2018")
            rows.append({"series": name, "kind": d["kind"], "h": h, "method": method, "k": k,
                         "param": param, "winkler": r["winkler"], "coverage": r["coverage"]})
    return rows


def select_params(tune, kinds=None):
    """One global value per method: smallest mean Winkler relative to SCP across tuning tasks."""
    t = tune if kinds is None else tune[tune.kind.isin(kinds)]
    ref = t[t.method == "SCP"].set_index(["series", "h"]).winkler
    t = t.join(ref.rename("ref"), on=["series", "h"])
    t = t.assign(rel=t.winkler / t.ref)
    best = {}
    for m, g in t.groupby("method"):
        k = g.groupby("k").rel.mean().idxmin()
        v = g[g.k == k].param.iloc[0]
        best[m] = None if pd.isna(v) else float(v)
    return best


# ---------------------------------------------------------------- stage 2: main / ablation / seeds
def main_task(job):
    cfg, raw = G["cfg"], G["raw"]
    (name, h), seed, params = job
    first = seed == cfg["seeds"][0]
    d = P.prepare(raw, name, h, cfg, seed=seed, quantiles=True)
    rows, series = [], {}
    methods = list(all_specs()) if first else list(P.METHODS)
    specs = [(m, params[m]) for m in methods]
    for method, param in specs:
        lo, hi = P.intervals(d, method, param, cfg)
        for period in ("test2019", "shift2020"):
            rows.append({"series": name, "kind": d["kind"], "h": h, "seed": seed, "method": method,
                         "period": period, **score(d, lo, hi, period)})
        if first and method in P.METHODS:
            i0, i1 = periods(d)["test2019"]
            m = P.eval_mask(d, i0, i1)[i0:i1]
            loss = winkler(d["y"][i0:i1], lo[i0:i1], hi[i0:i1], cfg["alpha"])
            series[method] = np.where(m, loss, np.nan).astype(np.float32)
            if name == "wind_DE" and h == 24:
                series[f"lo_{method}"], series[f"hi_{method}"] = lo[i0:].astype(np.float32), hi[i0:].astype(np.float32)
    # raw (unconformalised) quantile regression
    lo, hi = P.finalise(d["qlo"], d["qhi"])
    for period in ("test2019", "shift2020"):
        rows.append({"series": name, "kind": d["kind"], "h": h, "seed": seed, "method": "QR",
                     "period": period, **score(d, lo, hi, period)})
    extra = {}
    if first:
        i0, i1 = periods(d)["test2019"]
        m = P.eval_mask(d, i0, i1)
        e = d["y"][m] - d["pred"][m]
        extra["base"] = {"series": name, "kind": d["kind"], "h": h, "scale_mw": d["scale"],
                         "nmae": float(np.abs(e).mean()), "nrmse": float(np.sqrt((e ** 2).mean())),
                         "bias": float(e.mean()), "n_test": int(m.sum()),
                         "persistence_nmae": float(np.nanmean(np.abs(
                             d["y"] - pd.Series(d["y"]).shift(h if h == 1 else 24).to_numpy())[m]))}
        if name == "wind_DE" and h == 24:
            extra["example"] = {**series, "y": d["y"][i0:].astype(np.float32),
                                "time": d["index"][i0:].values.astype("datetime64[h]").astype(np.int64)}
    return rows, extra, ((name, h), {k: v for k, v in series.items() if k in P.METHODS} if first else None)


# ---------------------------------------------------------------- stage 3: robustness
def robust_task(job):
    cfg, raw = G["cfg"], G["raw"]
    (name, h), params, params_load = job
    seed = cfg["seeds"][0]
    d = P.prepare(raw, name, h, cfg, seed=seed, quantiles=True)
    rows = []
    rng = np.random.default_rng(1000 + h + sum(map(ord, name)))
    core = ["SCP", "KernelCP", "ACI", "QT", "NormQT", "LinQT", "CrispQT", "FuzzCal"]

    def add(scenario, level, method, data, lo, hi, period="test2019", alpha=None):
        rows.append({"series": name, "kind": data["kind"], "h": h, "scenario": scenario, "level": level,
                     "method": method, **score(data, lo, hi, period, alpha)})

    for sd in (0.25, 0.5, 1.0):                                    # noisy regime inputs
        z = d["z"] + rng.normal(0, sd, d["z"].shape)
        for m in ("KernelCP", "CrispQT", "FuzzCal"):
            add("context_noise", sd, m, d, *P.intervals(d, m, params[m], cfg, z=z, end=d["i_test"]))
    for frac in (0.2, 0.5, 0.8):                                   # lost feedback
        s = d["s"].copy()
        drop = rng.random(len(s)) < frac
        drop[: d["i_init"]] = False
        s[drop] = np.nan
        for m in core:
            add("missing_feedback", frac, m, d, *P.intervals(d, m, params[m], cfg, s=s, end=d["i_test"]))
    for factor in (1.5, 2.0):                                      # abrupt error-scale shift
        d2 = dict(d)
        y = d["y"].copy()
        i0 = int(np.searchsorted(d["index"], pd.Timestamp("2019-07-01")))
        y[i0:] = np.maximum(d["pred"][i0:] + factor * (y[i0:] - d["pred"][i0:]), 0)
        d2["y"] = y
        P.add_context(d2)
        d2["i_tune"] = i0                                          # evaluate July-December 2019
        for m in core:
            add("error_scale_shift", factor, m, d2, *P.intervals(d2, m, params[m], cfg, end=d["i_test"]))
    for alpha in (0.05, 0.2):                                      # other nominal levels
        for m in core:
            add("alpha", alpha, m, d, *P.intervals(d, m, params[m], cfg, alpha=alpha, end=d["i_test"]),
                alpha=alpha)
    for months in (1, 3):                                          # short initialisation history
        d3 = dict(d)
        s = d["s"].copy()
        s[: d["i_init"] - 730 * months] = np.nan
        d3["s"] = s
        for m in core:
            add("init_months", months, m, d3, *P.intervals(d3, m, params[m], cfg, end=d["i_test"]))
    for model in ("ridge", "mlp"):                                 # other base forecasters
        d4 = P.prepare(raw, name, h, cfg, seed=seed, model=model)
        for m in core:
            add("base_model", model, m, d4, *P.intervals(d4, m, params[m], cfg, end=d["i_test"]))
    if d["kind"] != "load":                                        # hyper-parameters tuned on load only
        for m in core:
            add("tuned_on_load_only", 0, m, d, *P.intervals(d, m, params_load[m], cfg, end=d["i_test"]))
    return rows


def efficiency(cfg, raw, params):
    d = P.prepare(raw, "wind_DE", 24, cfg, seed=cfg["seeds"][0], quantiles=True)
    n = d["i_test"] - d["i_init"]
    fx = cfg["fixed"]
    state = {"SCP": 2, "RollingCP": 2 * params["RollingCP"], "WeightedCP": 2 * fx["window"],
             "KernelCP": 3 * 2 * fx["window"], "ACI": 2 * fx["aci_window"] + 2, "PID": 6, "QT": 2,
             "NormQT": 2, "CQR-QT": 2, "LinQT": 6, "CrispQT": 18, "FuzzCal": 18}
    rows = []
    for m in P.METHODS:
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            P.intervals(d, m, params[m], cfg, end=d["i_test"])
            ts.append(time.perf_counter() - t0)
        rows.append({"method": m, "us_per_interval": float(np.median(ts) / n * 1e6),
                     "state_floats": int(state[m])})
    return rows


def rule_table(cfg, raw, params):
    """Final learned rule consequents for one interpretable example."""
    d = P.prepare(raw, "wind_DE", 24, cfg, seed=cfg["seeds"][0])
    mu = P.rules_for(d, {})[: d["i_test"]]
    s = d["s"][: d["i_test"]]
    out = {}
    for side, sign in (("upper", 1), ("lower", -1)):
        C.fuzzy_tracker(sign * s, cfg["alpha"] / 2, d["i_init"], d["h"], params["FuzzCal"], mu)
        out[side] = C.fuzzy_tracker.last_theta.tolist()
    return out


def load_cache(outdir):
    t = pd.read_csv(os.path.join(outdir, "tuning_2018.csv"))
    return {(r["series"], r["h"], r["method"], None if pd.isna(r["param"]) else float(r["param"])): r
            for r in t.to_dict("records")}


def run(cfg, outdir, workers=4, resume=False):
    os.makedirs(outdir, exist_ok=True)
    log = open(os.path.join(outdir, "experiment_logs", "run.log"), "a") if os.path.isdir(
        os.path.join(outdir, "experiment_logs")) else None
    if log is None:
        os.makedirs(os.path.join(outdir, "experiment_logs"))
        log = open(os.path.join(outdir, "experiment_logs", "run.log"), "a")
    t0 = time.time()

    def say(msg):
        line = f"[{time.time() - t0:8.1f}s] {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    raw = load_series(cfg)
    T = tasks(cfg)
    say(f"data loaded {raw.shape}; {len(T)} tasks; workers={workers}; python {sys.version.split()[0]}")
    cache = load_cache(outdir) if resume else {}
    with Pool(workers, initializer=_init, initargs=(cfg, raw, cache)) as pool:
        tune = pd.DataFrame([r for rows in pool.map(tune_task, T, chunksize=1) for r in rows])
        tune.to_csv(os.path.join(outdir, "tuning_2018.csv"), index=False)
        params = select_params(tune)
        params_load = select_params(tune, kinds=["load"])
        json.dump({"all_tasks": params, "load_only": params_load},
                  open(os.path.join(outdir, "selected_params.json"), "w"), indent=1)
        say(f"tuning done: {params}")

        jobs = [(t, s, params) for t in T for s in cfg["seeds"]]
        res = pool.map(main_task, jobs, chunksize=1)
        pd.DataFrame([r for rows, _, _ in res for r in rows]).to_csv(
            os.path.join(outdir, "raw_results.csv"), index=False)
        pd.DataFrame([e["base"] for _, e, _ in res if "base" in e]).to_csv(
            os.path.join(outdir, "base_forecasts.csv"), index=False)
        for _, e, _ in res:
            if "example" in e:
                np.savez_compressed(os.path.join(outdir, "example_wind_DE_h24.npz"), **e["example"])
        losses = {f"{k[0]}|{k[1]}|{m}": v for _, _, (k, s) in res if s for m, v in s.items()}
        np.savez_compressed(os.path.join(outdir, "test_losses.npz"), **losses)
        say("main, ablation and seed experiments done")

        rob = pool.map(robust_task, [(t, params, params_load) for t in T], chunksize=1)
        pd.DataFrame([r for rows in rob for r in rows]).to_csv(
            os.path.join(outdir, "robustness.csv"), index=False)
        say("robustness and generalisation done")

    _init(cfg, raw)
    pd.DataFrame(efficiency(cfg, raw, params)).to_csv(os.path.join(outdir, "efficiency.csv"), index=False)
    json.dump(rule_table(cfg, raw, params), open(os.path.join(outdir, "rules_wind_DE_h24.json"), "w"), indent=1)
    say("efficiency and rule extraction done")
