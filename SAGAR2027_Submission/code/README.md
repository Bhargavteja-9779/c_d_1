# Online Takagi-Sugeno fuzzy calibration of prediction intervals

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

## Second study: self-tuning fuzzy calibrator (v2)
Method in `src/models/adaptive.py`; rules for design and success fixed in advance in `PROTOCOL_v2.md`.
```bash
python experiments/v2_develop.py      # design choices, data up to 2018 only (about 30 min on 4 cores)
python experiments/v2_confirm.py      # frozen methods on 32 unused series (about 1 h 40 min)
python experiments/v2_check.py        # base accuracy and independent recomputation
python experiments/v2_forecasters.py  # post-hoc: ridge and MLP base forecasters
python experiments/v2_figures.py
python scripts/build_manuscript_v2.py # also imports scripts/build_manuscript.py (needs the v1 results)
```
Results are in `../results/v2`, figures in `../figures/v2`, the paper in `../manuscript/v2`.

## Third study: change inputs, correction layer, US and Australian tests (v3)
Rules fixed in advance in `PROTOCOL_v3.md` (read Amendment 1: a scoring bug found after the Australian run).
```bash
python experiments/v3_develop.py      # design choices, European data up to 2018 only (about 3 min)
python experiments/v3_external.py gef # Australian sites with and without weather forecasts (about 1 min)
python experiments/v3_external.py us  # US balancing authorities (about 17 min)
python experiments/v3_analysis.py     # primary tests, reserve quantities, figures
python experiments/v3_ridge.py        # post-hoc: ridge base forecaster on the US series
python experiments/v3_timing.py
python experiments/v3_persistence.py  # post-hoc: US base forecaster against persistence
python experiments/v3_example.py      # example week shown in Fig. 1 of the six-page paper
python experiments/v3_example_state.py # internal values drawn inside Fig. 2 (checked against Fig. 1)
python scripts/build_manuscript_v3.py # needs results of all three studies
```
Six-page conference version: put the conference's Word template at `code/data/template.docx` (or set
`TEMPLATE_DOCX`), then `python scripts/build_paper_template.py`; output in `../manuscript/v3_template`.
The coverage property of the correction layer and its proof are in `PROOF.md`.
Data for this study (not redistributed; see each provider's terms):
- EIA-930: the twelve files `EIA930_BALANCE_<year>_<Jan_Jun|Jul_Dec>.csv` for 2019-2024 from
  `https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/`, placed in `code/data/eia930/` or `$EIA_DIR`.
  EIA revises these files, so later downloads can differ slightly.
- GEFCom2014: `GEFCom2014.zip` as `code/data/GEFCom2014.zip` or `$GEFCOM_ZIP`
  (SHA-256 `d68d957270edd93b26a37d0f9b5e901f942abdf34c75eacbe14e417beb16e154`).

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
