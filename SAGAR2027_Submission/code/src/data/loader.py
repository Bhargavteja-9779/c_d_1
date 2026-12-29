"""Download, verify and load the Open Power System Data hourly file."""
import hashlib
import os
import urllib.request

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.path.join(HERE, "..", ".."))


def data_path():
    return os.environ.get("OPSD_CSV", os.path.join(CODE, "data", "opsd_60min.csv"))


def ensure_data(cfg):
    path = data_path()
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(cfg["data"]["url"], path)
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != cfg["data"]["sha256"]:
        raise RuntimeError(f"Checksum mismatch for {path}: {h.hexdigest()}")
    return path


def load_series(cfg):
    """Return a DataFrame with one column per '<kind>_<country>' series (UTC index)."""
    names = {col: f"{kind}_{cc}" for kind, m in cfg["series"].items() for cc, col in m.items()}
    df = pd.read_csv(ensure_data(cfg), usecols=["utc_timestamp", *names],
                     parse_dates=["utc_timestamp"], index_col="utc_timestamp")
    df.index = df.index.tz_localize(None)
    return df.rename(columns=names).asfreq("h")
