# Future forecasts at the Coast gauge

**None of the 14 combinations improved every metric.** Preserve the existing Coast occurrence forecast for same-issue matches at the station and use the grid’s conditional intensity fractions there. This keeps the Coast Brier score unchanged and improves the five-class forecast against the grid over the benchmark and December issue ranges. It does not establish a gain across Tel Aviv. These results do not activate a new model.

## Probability and intensity

The [experiment plan](PLAN.md) defines the formulas. Lower scores are better. Each reported score gives equal weight to +15, +30 and +60. RPS is the mean Brier error across the four cumulative intensity boundaries. Coast alone returns only a wet probability. Its row below uses grid intensity fractions conditional on rain, so the RPS describes the combined output. The earlier Phase 43 control has its own intensity distribution.

| Forecast | Benchmark Brier | Benchmark RPS | December Brier | December RPS | Holdout Brier | Holdout RPS |
|---|---:|---:|---:|---:|---:|---:|
| grid | 0.192884 | 0.119696 | 0.071748 | 0.043163 | 0.121159 | 0.073330 |
| coast | 0.120410 | 0.091420 | 0.054984 | 0.041881 | 0.087016 | 0.070530 |
| grid 5 | 0.120737 | 0.090886 | 0.054380 | 0.041092 | 0.085898 | 0.069001 |
| grid 10 | 0.121411 | 0.090556 | 0.053927 | 0.040394 | 0.085077 | 0.067648 |
| grid 25 | 0.125515 | 0.090800 | 0.053480 | 0.038836 | 0.084400 | 0.064641 |
| grid 50 | 0.139296 | 0.095306 | 0.055772 | 0.038035 | 0.089218 | 0.063145 |
| odds4 | 0.153515 | 0.101636 | 0.059264 | 0.040924 | 0.093470 | 0.067650 |
| adjusted 25 | 0.122648 | 0.090405 | 0.054011 | 0.040434 | 0.084534 | 0.067389 |
| raise | 0.120379 | 0.091419 | 0.055063 | 0.041960 | 0.087152 | 0.070684 |
| lower | 0.122718 | 0.090403 | 0.053801 | 0.040228 | 0.084165 | 0.066989 |
| low coast | 0.121200 | 0.091022 | 0.054488 | 0.041365 | 0.085732 | 0.069409 |
| high coast | 0.120451 | 0.090883 | 0.054602 | 0.041280 | 0.086218 | 0.069259 |
| weak echo | 0.120953 | 0.090892 | 0.054502 | 0.041427 | 0.085794 | 0.069523 |
| adjusted10 10 | 0.120481 | 0.090989 | 0.054943 | 0.041843 | 0.086399 | 0.070157 |
| sharpen | 0.122057 | 0.091758 | 0.055104 | 0.042224 | 0.086970 | 0.071320 |
| log pool | 0.152074 | 0.100291 | 0.057662 | 0.038715 | 0.091855 | 0.064061 |
| phase43 | 0.131017 | 0.107778 | — | — | — | — |

- **Benchmark.** The 561 issues on nine dates from November 26 to December 6 yield 1,683 forecasts, including 436 wet windows in four storm groups. The upward correction (`raise`) edges Coast by 0.000031 Brier. The paired 95% date interval for the difference spans −0.000078 to +0.000031. Its December Brier worsens.
- **December 12–17.** Of 1,236 Coast issues, 1,228 match the regional issue. Complete gauge measurements yield 3,648 forecasts, 386 wet, across three storm groups. The 25% grid blend cuts Brier by 2.74% versus Coast. The paired interval spans −0.004440 to +0.000066. Its error falls on dry-to-dry cases and after rain ends but rises at onset and in every wet storm group. On the benchmark this blend raises Brier by 4.24%.
- **December holdout.** The time split gives 1,644 forecasts, including 320 wet windows. One storm accounts for 317 of the wet windows. Moving a quarter of the way toward the corrected grid estimate only when lower (`lower`) reduces Brier by 3.28% relative to Coast here. The interval spans −0.007863 to +0.000463. This rule loses on the benchmark. At +30 the Coast and grid RPS values are 0.069313 and 0.069237 respectively, a small regression for the station composition.

## Holdout decisions with previously fitted thresholds

Fit the cutoff separately per method and lead by maximizing F1 on matched earlier rows only. Each issue's last verification minute precedes the six-hour dry gap. Score from December 15 at 06:00 UTC. Precision, recall and F1 are percentages. Misses and false alarms count five-minute windows.

| Forecast | Lead | Cutoff | Precision | Recall | F1 | Misses | False alarms |
|---|---:|---:|---:|---:|---:|---:|---:|
| grid | +15 | 0.76% | 51.7 | 99.1 | 67.9 | 1 | 101 |
| coast | +15 | 14.60% | 55.7 | 98.2 | 71.1 | 2 | 85 |
| grid 25 | +15 | 11.32% | 56.0 | 98.2 | 71.3 | 2 | 84 |
| lower | +15 | 12.36% | 56.3 | 98.2 | 71.6 | 2 | 83 |
| grid | +30 | 0.72% | 44.6 | 97.2 | 61.1 | 3 | 128 |
| coast | +30 | 7.61% | 39.7 | 98.1 | 56.5 | 2 | 158 |
| grid 25 | +30 | 5.84% | 39.7 | 98.1 | 56.5 | 2 | 158 |
| lower | +30 | 7.88% | 42.6 | 98.1 | 59.4 | 2 | 140 |
| grid | +60 | 0.93% | 39.5 | 89.5 | 54.8 | 11 | 144 |
| coast | +60 | 7.79% | 31.9 | 94.3 | 47.7 | 6 | 211 |
| grid 25 | +60 | 6.02% | 31.9 | 94.3 | 47.7 | 6 | 211 |
| lower | +60 | 6.53% | 31.9 | 94.3 | 47.7 | 6 | 211 |

At +30, the lower-only correction removes 18 false alarms relative to Coast at equal misses, yet still produces 12 more false alarms than the grid. Release cutoffs used all eligible archived data, including this holdout subset. The [detailed scores](results.json) report those diagnostics separately as `release`. Comparing earlier-fit candidates against both earlier-fit controls and release decisions is deliberately demanding. It cannot establish prospective performance.

## Reading the evidence

- `strict_wins` requires lower Brier, RPS, absolute mean bias and all four cumulative errors at every lead in each reported subset. It also requires higher precision, recall and F1 and fewer false alarms and misses on the holdout subset versus both controls. Ties fail. Brier still ranks probability forecasts under the repository policy.
- Class counts run from dry through heavy. The four `cumulative` values show individual intensity errors. Interval estimates use 2,000 resamples of whole UTC dates with all leads kept together. Storms may span dates and few dates are available. Intervals do not adjust for testing multiple variants. Researchers had already inspected all the observations.
- `delta_groups_vs_coast` gives [pair count, average Brier difference]. Negative favors the candidate. Missing readings or more than six hours between wet minutes start a new storm group. Transitions use verified Now and target labels for diagnostics only. A complete dry issue date has 1,440 observed dry UTC minutes. Dry-to-dry includes both active and quiet conditions.
- On benchmark issues the grid uses recorded radar projections and the December 17 future coefficients. Phase 43 uses the same recorded radar and gauge history. The December grid forecast archive predates the latest Now revision. Its three unchanged future leads are eligible. The December forecast records lack matching Phase 43 predictions.
- Benchmark input lags follow the recovered snapshots. The December Coast replay respects recorded receipt times for the extra motion correction, including the existing fallback. Direct upstream acquisition times are incomplete. Matching timestamps does not prove both experts were available before a publication deadline. These are paired model comparisons at one pixel, without a simulation of missed publications. No claim about Now, other stations or GPS transfer follows from this experiment.

The [serving parity test](test_experiment.py) passes all 1,228 matched issue pairs through the configured predictor at the Coast pixel. It checks all 3,684 future probabilities and conditional shares before removing incomplete labels. The test supplies synthetic publication clocks to isolate the composition step. It uses archived Now only to verify unchanged pass-through.
