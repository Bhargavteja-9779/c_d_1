# Protocol for the v3 study (written before any US or Australian series was scored)

## What is new
1. Correction layer: a zero-order fuzzy tracker added to the clipped v2 offsets (same nine rules).
2. Change-rate inputs: optional extra consequent inputs known at issue time.
3. Weather forecasts as base-forecaster inputs (Australian data).
4. External data outside Europe.
5. Reserve-cost analysis.

## Development (European data only; all 55 series have been seen)
2018 data, clean and with errors doubled from July 2018. Step 1: extra inputs with the best mean relative
Winkler score. Step 2: among correction steps whose score is within 1 % of the uncorrected one, the step with the
smallest mean regime gap. The result is "v3". Everything else keeps its v1/v2 value.

## External test A: US balancing authorities (EIA-930)
All demand, wind and solar series at least 99 % complete in 2019-2023 and in 2024 after cleaning, mean >= 50 MW
(demand: values <= 0.2 x training median or > 3 x training 99.5th percentile are missing; wind/solar: negatives
set to 0, values > 10 x training 99.5th percentile missing). Train 2019-2020, initialise 2021, run-in 2022,
test 2023, secondary test 2024. Horizons 1 h and 24 h, LightGBM, one seed. EIA "Adjusted" columns.
Primary comparisons on 2023, per series averaged over horizons, two-sided Wilcoxon, Holm over all five:
  R1 v2 vs fixed-step fuzzy, R2 v2 vs aggregated tracker, R3 v2 vs betting (Winkler): replication of v2,
     successful only if all three are better (median < 0, p < 0.05).
  N1 v3 vs v2, Winkler.   N2 v3 vs v2, regime coverage gap.
v3 is called more even if N2 is better (median < 0, p < 0.05) and the N1 median change is at most +1 %.
It is called more accurate only if N1 is also better with p < 0.05.

## External test B: GEFCom2014, 10 wind farms and 3 solar farms (Australia), with ECMWF forecasts
Day-ahead weather forecasts issued at 00 UTC for the next 24 h. h = 24 means: one issue per day at 00 UTC, so
power lags and calibration feedback are at least 24 h old. Base forecaster with and without weather inputs.
Train to end 2012, initialise Jan-Mar 2013, run-in Apr-Jun 2013, test from July 2013 (wind 6 months, solar 12).
Primary (v3, h = 24, per site, Holm over two): with weather vs without, Winkler score and coverage in the 10 %
of hours with the largest realised change.

## Reserve cost (descriptive)
Cost(R) = interval width + R x amount by which the outcome falls outside the interval, in MW, for R = 5, 10,
20, 50. R = 20 equals the Winkler score at 90 %.

All other comparisons are secondary. Results are reported whatever the outcome.

## Amendment 1 (after the Australian results had been seen; disclosed as a deviation)
An independent code audit found that solar scoring dropped February and March in test B: the daylight mask is
built from training climatology and the nine training months never include them. Months absent from training now
take the nearest months' climatology. No other dataset is affected. Test B was rerun. Before the fix the h = 24
weather effect was a median -29.4 % in Winkler score and +15.8 points in ramp coverage (13/13 sites each).

## Caveats on N2, noted before the US analysis was run
The regime gap groups hours with the same two inputs the correction layer uses, so it favours v3 by design.
The forecast ramp is now a v3 input, so ramp strata are no longer held out either. The gap over hour of day and
month, which no v3 component uses, is reported alongside N2.
