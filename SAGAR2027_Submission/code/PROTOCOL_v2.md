# Protocol for the v2 study (written before the development run and before any confirmation series was evaluated)

## Why a new protocol
The 2019 and 2020 results of the 23 original series have been seen. They cannot be used to confirm a method
designed afterwards.

## Development (design choices only)
Original 23 series, data up to 31 Dec 2018. Two conditions: clean 2018, and 2018 with forecast errors doubled from
1 July. Objective per configuration: mean over tasks of 0.5 x W/W_ref (clean) + 0.5 x W/W_ref (doubled), where W is
the 2018 Winkler score and W_ref that of the v1 FuzzCal. Each method takes its configuration with the lowest value.
The proposed self-tuning mechanism is whichever of (a) per-rule expert aggregation and (b) per-rule
miss-imbalance step control, both with first-order rules, has the lower objective.

## Confirmation
Series: every country-level load, wind and solar series in the data file that was NOT in the original study, is at
least 99 % complete in 2015-2019 and in Jan-Sep 2020, and has mean at least 50 MW in 2015-2019 (wind: total wind
generation where reported, else onshore). Horizons 1 h and 24 h. Same base forecaster, splits and delays. All v1
hyper-parameters stay at their v1 values; v2 settings come only from development.

Primary outcome: 2019 Winkler score, averaged per series over horizons and seeds.
Primary comparisons (two-sided Wilcoxon signed-rank over series, Holm over the three):
1. proposed v2 vs v1 FuzzCal
2. proposed v2 vs global aggregation of a single tracker (DtACI-style)
3. proposed v2 vs parameter-free betting tracker with the same fuzzy groups (after Bharti et al. 2026)
The v2 method is called an improvement only if it is better on all three (median < 0 and Holm p < 0.05).
Everything else (linear baselines, ablations, 2020, coverage gaps, stress tests) is secondary.
Results are reported whatever the outcome.

## Amendment 1 (after the first development run, before any confirmation series was evaluated)
1. The betting baseline diverged at h = 24 (2018 scores many orders of magnitude above the other methods)
   because betting assumes immediate feedback. It is replaced by the standard delayed-feedback reduction:
   h interleaved copies. The pooled version's development results are kept as "Betting-pooled".
2. The best aggregation settings (beta = 0.2, share = 0.001) were the smallest tried. The grid is extended with
   (beta, share) = (0, 0.001), (0.05, 0.001), (0.2, 0.0001), (0.05, 0.0001). beta = 0 is a plain average of the
   experts and is also carried to confirmation as the ablation "TSK-avg".
