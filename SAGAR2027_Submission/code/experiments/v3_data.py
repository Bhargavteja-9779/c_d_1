"""Loaders for the two external datasets of PROTOCOL_v3.md. Selection and cleaning use data quality only."""
import glob
import hashlib
import io
import os
import zipfile

import numpy as np
import pandas as pd

# directories holding the downloaded files (not redistributed; see README)
EIA_DIR = os.environ.get("EIA_DIR", os.path.join(os.path.dirname(__file__), "..", "data", "eia930"))
GEF_ZIP = os.environ.get("GEFCOM_ZIP", os.path.join(os.path.dirname(__file__), "..", "data", "GEFCom2014.zip"))

EIA_SPLITS = {"train_start": "2019-01-01", "train_end": "2021-01-01", "init_end": "2022-01-01",
              "tune_end": "2023-01-01", "test_end": "2024-01-01", "shift_end": "2025-01-01"}
GEF_SPLITS = {"wind": {"train_start": "2012-01-01", "train_end": "2013-01-01", "init_end": "2013-04-01",
                       "tune_end": "2013-07-01", "test_end": "2014-01-01", "shift_end": "2014-01-01"},
              "solar": {"train_start": "2012-04-01", "train_end": "2013-01-01", "init_end": "2013-04-01",
                        "tune_end": "2013-07-01", "test_end": "2014-07-01", "shift_end": "2014-07-01"}}


def load_eia():
    """Hourly demand, wind and solar by US balancing authority, UTC, plus the selection table."""
    frames = []
    for path in sorted(glob.glob(os.path.join(EIA_DIR, "EIA930_BALANCE_20*.csv"))):
        head = pd.read_csv(path, nrows=0).columns
        adj = lambda fuel: [c for c in head if f"from {fuel}" in c and "(Adjusted)" in c]
        use = ["Balancing Authority", "UTC Time at End of Hour", "Demand (MW) (Adjusted)", *adj("Wind"),
               *adj("Solar")]
        df = pd.read_csv(path, usecols=use, thousands=",", low_memory=False)
        out = pd.DataFrame({"ba": df["Balancing Authority"],
                            "time": pd.to_datetime(df["UTC Time at End of Hour"], format="%m/%d/%Y %I:%M:%S %p"),
                            "load": pd.to_numeric(df["Demand (MW) (Adjusted)"], errors="coerce")})
        for kind, fuel in (("wind", "Wind"), ("solar", "Solar")):
            out[kind] = df[adj(fuel)].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=1)
        frames.append(out)
    long = pd.concat(frames, ignore_index=True).drop_duplicates(["ba", "time"])
    index = pd.date_range(EIA_SPLITS["train_start"], EIA_SPLITS["shift_end"], freq="h", inclusive="left")

    series, rows = {}, []
    for kind in ("load", "wind", "solar"):
        wide = long.pivot(index="time", columns="ba", values=kind).reindex(index)
        for ba in wide:
            x = wide[ba].astype(float)
            train = x[: "2020-12-31 23:00"]
            top = train.quantile(0.995)
            if kind == "load":                       # gross errors only
                x = x.where((x > 0.2 * train.median()) & (x <= 3 * top))
            else:
                x = x.clip(lower=0).where(lambda v: v <= 10 * top)
            a, b = x["2019-01-01":"2023-12-31 23:00"], x["2024-01-01":]
            ca, cb, mean = a.notna().mean(), b.notna().mean(), a.mean()
            ok = bool(ca >= 0.99 and cb >= 0.99 and mean >= 50 and top > 0)
            rows.append({"kind": kind, "ba": ba, "complete_2019_23": ca, "complete_2024": cb, "mean_mw": mean,
                         "included": ok})
            if ok:
                series[f"{kind}_{ba}"] = x
    return pd.DataFrame(series, index=index), pd.DataFrame(rows)


def _weather_wind(df):
    ws10, ws100 = np.hypot(df.U10, df.V10), np.hypot(df.U100, df.V100)
    ang = np.arctan2(df.V100, df.U100)
    return pd.DataFrame({"ws10": ws10, "ws100": ws100, "ws100_cubed": ws100 ** 3, "dir_sin": np.sin(ang),
                         "dir_cos": np.cos(ang)})


def _weather_solar(df):
    out = df.filter(like="VAR").copy()
    run = (out.index - pd.Timedelta("1h")).normalize()      # forecasts run at 00 UTC, hours 01..24
    for c in ("VAR169", "VAR175", "VAR178", "VAR228"):      # accumulated fields -> hourly amounts
        out[c] = out[c].groupby(run).diff().fillna(out[c])
    return out


def load_gefcom():
    """Return {kind: (power frame, {series name: weather-forecast frame})}."""
    outer = zipfile.ZipFile(GEF_ZIP)
    inner = lambda n: zipfile.ZipFile(io.BytesIO(outer.read(f"GEFCom2014 Data/GEFCom2014-{n}_V2.zip")))
    read = lambda z, name: pd.read_csv(io.BytesIO(z.read(name)))
    stamp = lambda s: pd.to_datetime(s, format="%Y%m%d %H:%M")

    w = inner("W")
    nested = lambda p: zipfile.ZipFile(io.BytesIO(w.read(p)))
    hist = nested("Wind/Task 15/Task15_W_Zone1_10.zip")
    fut = nested("Wind/Task 15/TaskExpVars15_W_Zone1_10.zip")
    sol = read(w, "Wind/Solution to Task 15/solution15_W.csv")
    wind, wind_x = {}, {}
    for zone in range(1, 11):
        a = read(hist, next(n for n in hist.namelist() if n.endswith(f"_Zone{zone}.csv")))
        b = read(fut, next(n for n in fut.namelist() if n.endswith(f"_Zone{zone}.csv")))
        b = b.merge(sol[sol.ZONEID == zone][["TIMESTAMP", "TARGETVAR"]], on="TIMESTAMP", how="left")
        t = pd.concat([a, b], ignore_index=True)
        t.index = stamp(t.TIMESTAMP)
        t = t[~t.index.duplicated()].asfreq("h")
        wind[f"wind_{zone}"], wind_x[f"wind_{zone}"] = t.TARGETVAR, _weather_wind(t)

    s = inner("S")
    pred = read(s, "Solar/Task 15/predictors15.csv")
    train = read(s, "Solar/Task 15/train15.csv")
    last = read(s, "Solar/Solution to Task 15/Solution to Task 15.csv")
    power = pd.concat([train, last])
    solar, solar_x = {}, {}
    for zone in (1, 2, 3):
        t = pred[pred.ZONEID == zone].copy()
        t.index = stamp(t.TIMESTAMP)
        p = power[power.ZONEID == zone]
        p = pd.Series(p.POWER.to_numpy(), index=stamp(p.TIMESTAMP))
        t = t[~t.index.duplicated()].asfreq("h")
        solar[f"solar_{zone}"] = p[~p.index.duplicated()].reindex(t.index)
        solar_x[f"solar_{zone}"] = _weather_solar(t.drop(columns=["TIMESTAMP", "ZONEID", "POWER"]))
    return {"wind": (pd.DataFrame(wind), wind_x), "solar": (pd.DataFrame(solar), solar_x)}


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
