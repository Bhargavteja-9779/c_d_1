# FuzzCal: online Takagi-Sugeno fuzzy quantile calibration

Prediction intervals for load, wind and solar forecasts with delayed feedback.

## Reproduce
```bash
cd SAGAR2027_Submission/code
pip install -r requirements.txt          # Python 3.13, CPU only
python -m unittest discover -s tests -v  # leakage, partition and coverage-bound checks (no data needed)
python run_all.py --mode quick           # 6 series, 1 seed; output in ../quick_run/
python run_all.py --mode full            # 23 series x 2 horizons x 5 seeds; about 2 h on 4 cores
python scripts/build_manuscript.py       # DOCX + PDF from ../results (PDF needs LibreOffice with Math)
python scripts/build_extras.py           # supplementary tables and cover letter
```

## Data
Open Power System Data, *Time series*, version 2020-10-06, hourly file (about 124 MiB). It is downloaded on first
use to `code/data/opsd_60min.csv` and checked against the SHA-256 in `config/config.json`. To reuse a local
copy, set `OPSD_CSV=/path/to/file.csv`. The file is not redistributed here; see the provider's terms.

## Protocol (fixed before test results were seen)
| Period | Use |
|---|---|
| 2015-2016 | train base forecasters |
| 2017 | initialise calibrators, place fuzzy sets |
| 2018 | choose one global hyper-parameter value per calibrator |
| 2019 | test |
| Jan-Sep 2020 | natural distribution shift |

A forecast for time `t` at horizon `h` uses observations up to `t-h`; calibrators are updated with the same delay.

## Layout
`src/data` loader - `src/preprocessing` features - `src/models` base forecasters, fuzzy sets, calibrators -
`src/training` pipeline - `src/evaluation` metrics - `src/statistics` tests - `src/visualization` figures/tables -
`experiments/run_experiments.py` all experiments - `config/config.json` every setting.

Outputs: `../results` (raw CSV/JSON/NPZ and log), `../tables`, `../figures`.
