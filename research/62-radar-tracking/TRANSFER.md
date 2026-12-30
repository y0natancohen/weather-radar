# Does projected radar improve rain probabilities?

## Verdict

Keep the motion forecast at Coast. The 25% blend beat Phase 51 on the benchmark but raised Brier against the serving motion model at every lead. Mean Brier rose from 0.120410 to 0.121340 on 1,683 pairs spanning four wet storms. All three paired intervals include zero. On 3,672 receipt pairs across three wet storms, mean Brier fell from 0.055099 to 0.054513. Even the coverage-only blend reached 0.054309 there. That later result gives little evidence for a new tracker.

At the Coast pixel, every regional lead improved over the served grid. **Most of that gain came from refitting.** The earlier Phase 61 refit alone reduced pooled Brier from 0.048762 to 0.037274. Adding the frozen projection produced 0.036657. The unshipped Phase 61 proposal with its additional +30 tracker scored 0.036327. It retained an advantage at +15 and +30. Its +30 decision used these later outcomes.

| Regional lead | Choice minus refit, 95% interval | Phase 61 proposal Brier | Frozen choice Brier |
| --- | ---: | ---: | ---: |
| +15 | +0.000947 (−0.000528 to +0.002651) | 0.026187 | 0.027134 |
| +30 | −0.002275 (−0.004660 to +0.000129) | 0.032563 | 0.033127 |
| +60 | −0.000523 (−0.001068 to −0.000071) | 0.050233 | 0.049710 |

At +60 the spread operator improved Brier by just 0.000065 over the same extra features with combined LK. Its paired interval spans −0.000742 to +0.000529. The exploratory ensemble reached 0.049619. This supports another comparison of extra projected features at +60. It leaves the advantage of spread itself uncertain.

**Very dry forecasts during rain.** Among pooled windows with rain at issue, the served grid predicted below 1% at +15, +30 and +60 on 86, 105 and 105 occasions. Rain verified at target on 22, 26 and 38 of those occasions. The frozen choice gave 13, 16 and 3 such very dry forecasts, of which 2, 3 and 0 were wet. These raw counts describe different subsets. The comparison does not verify an individual live forecast.

Pooled grid recall and F1 rose at every lead, while precision fell. On the receipt-only sample, the +15 F1 fell from 0.763 to 0.677. The +30 and +60 changes were small. The regional conclusions concern one gauge and eight to nine pooled wet storms per lead.

## Design fixed before opening outcomes

This is an offline retrospective comparison at the Coast gauge. No live model, forecast, cutoff or user report changes. The radar selection file fixes a flow and forecast operator per lead before this replay. The new features use the same four input images as each reference. The first image precedes issue by 25 minutes. The last precedes issue by ten minutes. Historical receipt times are assumed. Recent inputs must pass the original receipt filter.

- For each +15, +30 and +60 target, sample the projected echo coverage and rank at the station and their Gaussian averages over 25 × 25 cells. The widths are 2.5, 4 and 7 pixels. Apply the square root to the four summaries. Keep these features identical across tracker arms except for the projection source. Include Phase 61's earlier-selected radar features as covariates. This tests incremental movement information relative to an existing motion-aware model.
- Fit a five-class ridge softmax per horizon using the Phase 57 fitter. Compare coverage-only recalibration, the Phase 61 feature refit alone, the same refit plus Lucas–Kanade transport, plus Lucas–Kanade with existing growth and smoothing, and plus the frozen radar choice. Last three arms have identical fitting budgets. The existing growth projection is the main matched control. If it wins the radar comparison, its downstream difference from itself must be zero.
- For the regional forecast, use the Phase 61 panel and design weights. Fit before January 2026. Use January through June for alert cutoffs. Evaluate the later historical sample and December receipt replay separately and pooled. Rescore the offline Phase 61 tracking proposal and the Phase 43 reference where available. The proposal's +30 choice used the receipt sample. This gives it a retrospective advantage. Keep Now unchanged.
- For Coast, fit the same radar-only challengers separately on all 1,333 v2 training issues. Use 25% challenger and 75% served motion probability as a fixed, untuned test of adding the new signal. This keeps weather, gauge and missingness information in the same frozen forecast. Never fit the new model to in-sample predictions of the later-fitted Coast incumbent. Verify Phase 51 and the served motion submission on every registered evaluation key. Reuse the grid conditional intensity shares for all binary Coast arms. Fit alert cutoffs on the 561 out-of-training evaluation issues for the December receipt check only. Also compare every arm at 50% and the current served cutoff as retrospective diagnostics.
- Report Brier by lead with equal-lead means, class probabilities, cumulative errors and normalized RPS. Use complete five-minute centered labels. Missing windows are ineligible. Count transition endpoints using the complete centered window at issue and at target. Rain history at verification never enters the tracker. Compare confidence below 1%, dry-day alerts and paired uncertainty. No champion decision follows.

## Comparisons and interpretation

The frozen choice is LK with growth and smoothing at +15 and +30, then LK with spread at +60. The shorter leads therefore test the same operator as the combined control. No difference is attributable to changing transport on those leads. The separate refit adds information relative to the served product. The other arms are exploratory. They include rank flow, path spread at every lead, adaptive blur and the radar ensemble. The ensemble uses earlier-only quarterly fits and equal weights until its first eligible fit. No gauge score selected these operators.

The regional test partitions match the prior Phase 61 panel. They include the receipt sample with unit weights and the sampled historical rows with their original design weights. The test calendar starts in July 2026. Some historical dates overlap the radar confirmation period. The December receipt panel and v2 evaluation follow that period. Repeated historical studies share the same gauge events. Intervals ignore model searches.

The Coast scoring mask uses the exact forecast archive, the benchmark scorer and unit weights. Every station arm that adds a radar fit uses the same 25% mixture. For December, apply that mixture to a strict four-scan sequence ending ten minutes before issue. Otherwise keep the issued motion replay unchanged, including its older-scan policy. Report both the full calendar and the strict subset. Phase 51 receipt times for some direct inputs remain unavailable. The current product cutoffs were fitted on later issues. Treat them as retrospective diagnostics. For the full December comparison, also run the repository decision pipeline with its original dry-gap split and independent threshold checks.

In the [aggregate results](transfer.json), each group or calibration bin contains the number of windows, wet count, mean probability, observed frequency and Brier score. The last three values use the sample weights. Bins start at 0%, 1%, 10%, 25%, 50% and 75%. Empty bins are null. A dry break requires dry endpoints with a positive issue-time radar feature. A complete dry date requires all 1,440 UTC target-day minute readings to be zero. The false-alert rate per dry day counts actual sampled alerts without extrapolation to missing issues. For receipt issues outside the strict subset the radar activity flag is unavailable. Those rows stay in overall, quiet-day and transition scores.

For each lead, resample paired storm groups 5,000 times with seed 62. A gap in observations or more than six hours between positive minutes separates storms. Find the globally nearest measured tip first, breaking a tie in favor of the earlier tip. Assign a window to its storm only when that tip is within six hours and the interval contains no missing minute. Otherwise assign the window to its UTC date, even when the tip on the opposite side would qualify. Recompute the weighted paired difference for each draw. Negative changes favor the first arm. The small number of wet storms limits generalization.

### Probability scores

The grid and Coast samples differ. Compare within a row. The frozen choice uses the same transfer features as the combined column at +15 and +30 and the spread column at +60. The three leads have equal weight in each summary.

| Panel | Lead | Served | Coverage | Refit | Pure | Combined | Spread | Rank | Adaptive | Ensemble | Frozen choice | 95% Δ vs served |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Grid | +15 | 0.04411 | 0.02799 | 0.02619 | 0.02751 | 0.02713 | 0.02774 | 0.02757 | 0.02737 | 0.02771 | 0.02713 | -0.02926 to -0.00249 |
| Grid | +30 | 0.04506 | 0.03669 | 0.03540 | 0.03340 | 0.03313 | 0.03286 | 0.03478 | 0.03338 | 0.03317 | 0.03313 | -0.02055 to -0.00214 |
| Grid | +60 | 0.05712 | 0.05518 | 0.05023 | 0.04978 | 0.04977 | 0.04971 | 0.05024 | 0.05005 | 0.04962 | 0.04971 | -0.01299 to -0.00069 |
| Grid history | +15 | 0.04363 | 0.02756 | 0.02524 | 0.02675 | 0.02623 | 0.02702 | 0.02681 | 0.02653 | 0.02683 | 0.02623 | -0.03050 to -0.00020 |
| Grid history | +30 | 0.04362 | 0.03525 | 0.03462 | 0.03244 | 0.03206 | 0.03162 | 0.03412 | 0.03232 | 0.03210 | 0.03206 | -0.02131 to +0.00016 |
| Grid history | +60 | 0.05836 | 0.05659 | 0.05065 | 0.05015 | 0.05017 | 0.05032 | 0.05072 | 0.05036 | 0.05012 | 0.05032 | -0.01410 to -0.00024 |
| Grid recent | +15 | 0.04744 | 0.03089 | 0.03270 | 0.03273 | 0.03334 | 0.03272 | 0.03273 | 0.03311 | 0.03370 | 0.03334 | -0.03643 to +0.00202 |
| Grid recent | +30 | 0.05493 | 0.04656 | 0.04079 | 0.04000 | 0.04045 | 0.04137 | 0.03929 | 0.04064 | 0.04051 | 0.04045 | -0.02909 to +0.00086 |
| Grid recent | +60 | 0.04853 | 0.04545 | 0.04738 | 0.04724 | 0.04706 | 0.04550 | 0.04693 | 0.04795 | 0.04617 | 0.04550 | -0.00733 to +0.00019 |
| Coast v2 | +15 | 0.09176 | 0.09281 | 0.09268 | 0.09292 | 0.09290 | 0.09254 | 0.09300 | 0.09293 | 0.09287 | 0.09290 | -0.00180 to +0.00226 |
| Coast v2 | +30 | 0.11731 | 0.11778 | 0.12023 | 0.11776 | 0.11762 | 0.11732 | 0.11842 | 0.11747 | 0.11766 | 0.11762 | -0.00516 to +0.00657 |
| Coast v2 | +60 | 0.15217 | 0.15658 | 0.15447 | 0.15418 | 0.15415 | 0.15350 | 0.15452 | 0.15375 | 0.15403 | 0.15350 | -0.00529 to +0.00303 |
| Coast recent | +15 | 0.04219 | 0.04170 | 0.04173 | 0.04180 | 0.04179 | 0.04170 | 0.04172 | 0.04179 | 0.04176 | 0.04179 | -0.00123 to +0.00065 |
| Coast recent | +30 | 0.05190 | 0.05162 | 0.05153 | 0.05121 | 0.05127 | 0.05122 | 0.05112 | 0.05127 | 0.05125 | 0.05127 | -0.00127 to -0.00006 |
| Coast recent | +60 | 0.07121 | 0.06961 | 0.07053 | 0.07046 | 0.07046 | 0.07047 | 0.07052 | 0.07055 | 0.07045 | 0.07047 | -0.00130 to -0.00023 |
| Coast strict | +15 | 0.04075 | 0.03969 | 0.03977 | 0.03991 | 0.03990 | 0.03970 | 0.03975 | 0.03990 | 0.03983 | 0.03990 | -0.00279 to +0.00135 |
| Coast strict | +30 | 0.05677 | 0.05617 | 0.05598 | 0.05528 | 0.05541 | 0.05530 | 0.05508 | 0.05541 | 0.05537 | 0.05541 | -0.00284 to -0.00013 |
| Coast strict | +60 | 0.06429 | 0.06082 | 0.06282 | 0.06266 | 0.06267 | 0.06269 | 0.06280 | 0.06287 | 0.06265 | 0.06269 | -0.00292 to -0.00050 |

| Panel | Rows by lead | Wet by lead | Served Brier | Choice Brier | Served RPS | Choice RPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grid | 3465, 3465, 3465 | 348, 336, 316 | 0.048762 | 0.036657 | 0.028073 | 0.023558 |
| Grid history | 2666, 2666, 2669 | 288, 274, 268 | 0.048536 | 0.036203 | 0.027878 | 0.023331 |
| Grid recent | 799, 799, 796 | 60, 62, 48 | 0.050299 | 0.039762 | 0.029408 | 0.025115 |
| Coast v2 | 561, 561, 561 | 137, 148, 151 | 0.120410 | 0.121340 | 0.091420 | 0.090509 |
| Coast recent | 1228, 1225, 1219 | 130, 130, 129 | 0.055099 | 0.054513 | 0.041929 | 0.041489 |
| Coast strict | 566, 565, 561 | 56, 62, 46 | 0.053940 | 0.052668 | 0.040738 | 0.039782 |

### Alerts and dry confidence

Each triplet gives precision, recall and F1. Fit cutoffs on earlier rows for the pooled regional sample and Coast receipt replay. Use 50% on the benchmark Coast sample because no earlier independent predictions of the full motion forecast are available for that fit. The final columns give observed wet windows among forecasts below 1%.

| Panel | Lead | Served cutoff | Choice cutoff | Served P / R / F1 | Choice P / R / F1 | Served below 1% | Choice below 1% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Grid | +15 | 6.88% | 31.61% | 0.818 / 0.608 / 0.698 | 0.740 / 0.759 / 0.749 | 45 / 2956 | 12 / 2722 |
| Grid | +30 | 1.84% | 11.35% | 0.423 / 0.751 / 0.542 | 0.416 / 0.847 / 0.558 | 61 / 2942 | 10 / 2650 |
| Grid | +60 | 3.27% | 19.36% | 0.320 / 0.315 / 0.318 | 0.294 / 0.494 / 0.368 | 85 / 2916 | 3 / 2523 |
| Grid recent | +15 | 6.88% | 31.61% | 0.704 / 0.833 / 0.763 | 0.629 / 0.733 / 0.677 | 4 / 685 | 2 / 620 |
| Grid recent | +30 | 1.84% | 11.35% | 0.480 / 0.774 / 0.593 | 0.450 / 0.871 / 0.593 | 11 / 681 | 2 / 612 |
| Grid recent | +60 | 3.27% | 19.36% | 0.365 / 0.562 / 0.443 | 0.316 / 0.750 / 0.444 | 8 / 652 | 2 / 558 |
| Coast v2 | +15 | 50.00% | 50.00% | 0.814 / 0.672 / 0.736 | 0.794 / 0.620 / 0.697 | — | — |
| Coast v2 | +30 | 50.00% | 50.00% | 0.779 / 0.595 / 0.674 | 0.802 / 0.547 / 0.651 | — | — |
| Coast v2 | +60 | 50.00% | 50.00% | 0.654 / 0.351 / 0.457 | 0.754 / 0.285 / 0.413 | — | — |
| Coast recent | +15 | 35.19% | 29.42% | 0.608 / 0.869 / 0.715 | 0.592 / 0.892 / 0.712 | — | — |
| Coast recent | +30 | 50.41% | 30.28% | 0.655 / 0.700 / 0.677 | 0.575 / 0.854 / 0.687 | — | — |
| Coast recent | +60 | 16.76% | 14.76% | 0.371 / 0.806 / 0.509 | 0.363 / 0.814 / 0.502 | — | — |

## Reproduction

Run the radar study through `consensus.py train` first to create the private weights file for the ensemble. Then run in this checkout with the locked environment. Set `DATA` to the directory containing `v2-centered` and `EVIDENCE` to the separate Phase 61 regional study folder containing `panel.npz`, `tracks.npz` and `tracking.json`. These archives are required for the full replay. They are unnecessary for the unit tests. Use the Phase 32 conflict-checked historical inventory at `.radar-week/62/manifest.json` and the Phase 61 receipt capture at `.radar-week/62/recent.gz`. Reuse the Phase 59 Coast panel or rebuild it locally from the verified snapshots. Check source and feature hashes in the report. Keep private captures, derived arrays, forecasts and HTML outside version control.

```sh
s=research/62-radar-tracking
base=.radar-week/62
out="$base/transfer"
panel="$out/panel.npz"
mkdir -p "$out"
uv run --locked python research/coast-transfer/panel59.py "$DATA/v2-centered" "$panel" --workers 2
run_transfer() {
  uv run --locked python "$s/transfer.py" --input "$base" --data "$DATA" \
    --evidence "$EVIDENCE" --panel "$panel" --output "$out" "$@"
}
run_transfer --flow lk --variant pure,combined,spread
run_transfer --flow rank --variant pure
run_transfer --flow lk --variant adaptive
uv run --locked python "$s/consensus.py" export
run_transfer --consensus
uv run --locked python research/coast-benchmark/score.py --data "$DATA" \
  --version v2-centered --candidate "$out/coast.csv"
uv run --locked --with plotly==7.2.0 python "$s/rain_charts.py" "$out"
uv run --locked python -m unittest discover -s "$s" -p 'test_transfer.py'
```

Each of the 13,552 forecast inputs produced finite summaries. The optical flow library raised singular-matrix warnings during outlier detection. Independent recomputation on 37 sets of scans gave exactly matching features across all five single-flow operators.

The private `rain.html` contains the full precision–recall sweep. It works offline. The aggregate stores eleven common cutoffs. The repository decision pipeline runs inside the transfer script. Its benchmark verdict applies only to Phase 51. A lower score than Phase 51 alone does not establish a gain over the current motion product.

The stored curves digest identifies the original private archive. For those curves use the chart reader and report from commit `6370e25`. When running this revision, regenerate the curves and report together so their keys and digest match.
