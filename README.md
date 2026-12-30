# How Wrong Can the Forecast Be?

Self-tuning fuzzy error bands for load, wind and solar power. A calibrator sits on top of an existing point forecaster
and turns each forecast into a 90 % prediction interval, learning its own step size while it runs.

![Method](SAGAR2027_Submission/figures/v3/paper_architecture.png)

## What was found

| Finding | Scope |
|---|---|
| Fixed error bands aimed at 90 % covered 80 % (86 % without solar) | 92 US series, 2023 |
| The self-tuning calibrator had a lower (better) median interval score than the fixed-step, aggregated-tracker and betting calibrators, by 2.6, 7.5 and 3.1 % | same, not used in its design |
| Its coverage was less even across operating conditions than the fixed-step calibrator's; a correction layer fixes that at about 2 % worse score | same |
| Weather forecasts lowered the day-ahead score by a median 28 %, far more than changing the calibrator | 13 Australian wind and solar sites |
| Large sudden changes remain poorly covered | all data sets |

These are results on historical data. No grid was operated or simulated, and the limitations are listed in the paper.

## Where things are

| Path | Content |
|---|---|
| [`SAGAR2027_Submission/code`](SAGAR2027_Submission/code) | method, experiments, tests; see its README to reproduce |
| [`SAGAR2027_Submission/code/PROOF.md`](SAGAR2027_Submission/code/PROOF.md) | coverage property of the correction layer |
| [`PROTOCOL_v2.md`](SAGAR2027_Submission/code/PROTOCOL_v2.md), [`PROTOCOL_v3.md`](SAGAR2027_Submission/code/PROTOCOL_v3.md) | test rules committed before testing, with amendments |
| [`SAGAR2027_Submission/results`](SAGAR2027_Submission/results) | raw results behind every number |

The data are public and not redistributed here: Open Power System Data, the U.S. EIA Hourly Electric Grid Monitor
(Form EIA-930) and GEFCom2014.
