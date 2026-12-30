"""python run_all.py --mode quick|full  : reproduces every result, table and figure."""
import argparse
import json
import os
import platform
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from experiments import run_experiments as E          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["quick", "full"], default="quick")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--resume", action="store_true", help="reuse results/tuning_2018.csv")
    args = ap.parse_args()
    cfg = json.load(open(os.path.join(HERE, "config", "config.json")))
    root = os.path.abspath(os.path.join(HERE, ".."))
    if args.mode == "quick":
        cfg["series"] = {k: {c: v[c] for c in ["DE", "DK"]} for k, v in cfg["series"].items()}
        cfg["seeds"] = [0]
        cfg["grids"] = {k: v[2:5] for k, v in cfg["grids"].items()}
        root = os.path.join(root, "quick_run")
    device = "cpu"     # LightGBM / scikit-learn / NumPy only; no GPU is used
    print(f"mode={args.mode} device={device} platform={platform.platform()}")
    out = os.path.join(root, "results")
    E.run(cfg, out, args.workers, args.resume)
    from src.statistics import tests
    from src.visualization import report
    tests.run(out, cfg)
    from experiments import error_analysis
    error_analysis.run(cfg, out)
    from experiments import extra_experiments
    extra_experiments.run(cfg, out, args.workers)
    report.run(out, os.path.join(root, "figures"), os.path.join(root, "tables"), cfg)


if __name__ == "__main__":
    main()
