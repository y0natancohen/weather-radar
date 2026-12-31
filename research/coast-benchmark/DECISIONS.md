# Unified champion review

Use [one Coast dataset with chronological roles](../coast-history/SPLITS.md). The 561 benchmark issues determine the official RPS. The three future anchor cutoffs use 656 earlier issues plus 126 on-time December 29 issues. The nine intermediate cutoffs use all 1,217 original matches plus those 126. The [eligibility audit](../coast-history/ELIGIBILITY.md) found no new benchmark issues under those rules.

Use `v3-peak3` at matched Coast. The [release](../84-dec29/RELEASE.md) replaces the [quarter-weight reference](../82-quarter/RELEASE.md) with native coast84_motion25 forecasts on the same 561 issues. The research loop and promotion command both call `rps_score.compare`. Keep the separate radar tracker judge for historical experiments.

## Target and ranking

At each issue take Now, +15, +30 and +60 minutes. For each target require the five minute-ending gauge depths at offsets −2 through +2. Use the maximum of the three consecutive three-minute means in mm/min. At zero choose Dry. Positive rates start at Light. Moderate, Heavy and Violent begin at 1/24, 1/6 and 5/6 mm/min, respectively. These are 2.5, 10 and 50 mm/h equivalents. A burst can qualify anywhere in the window. Use only features available by issue, including for Now.

For each forecast compute squared probability error at the Rain, Moderate+, Heavy+ and Violent boundaries. Average the four errors, then average observations within each lead and give each lead 25%. Compare both models on every registered key. Only a strictly lower normalized five-class RPS qualifies for review. Ties and losses keep the incumbent. Never compare raw native scores across different outcomes. If training labels differ, convert forecasts to the common distribution using a mapping fitted outside evaluation.

## Build and score

Use Python 3.12 from the checkout root. Set `HISTORY` to the private [Coast dataset](../coast-history/README.md), `history.npz`. Its 21,515 unique issues include 1,217 matched issues. The builder checks the snapshot digest and uses the registered scoring mask. The other matched issues support cutoff fitting. Additional observations stay unassigned until the [split review](../../RESEARCH_TODO.md). In research exports, `benchmark` and `cutoff_fit` identify the purpose of each statistic. Only the benchmark score ranks models.

Set `INCUMBENT` to the [native submission](../84-dec29/RELEASE.md#reproduce). The builder checks overlapping gauge minutes and writes the reference predictions and verification labels for the scorer. The scorer checks the benchmark digest and configured incumbent. Apply the [training-only v7 map](v7-rate-map.json) only within the predictor. Never translate a native rate submission twice. Keep all issue-level files outside Git.

```sh
r=research/coast-benchmark
DATA=.radar-week/coast-benchmark
uv run --locked python "$r/freeze_rate.py" "$HISTORY" --incumbent "$INCUMBENT" --data "$DATA"
uv run --locked python "$r/rps_score.py" candidate.json --data "$DATA"
uv run --locked python "$r/promote.py" --data "$DATA" --candidate candidate.json \
  --archive cutoffs.json.gz --output .radar-week/decisions/challenger
```

Generate a UTF-8 JSON submission with the following fields. The timestamps in `benchmark.json` under `incumbent.issues` match the original [v2 input snapshots](README.md#input-contract). Use only those timestamps when scheduling predictions. The other fields of that file are verification data.

| Field | Required value |
|---|---|
| version | `v3-peak3` |
| metric_id | `normalized_rps_4x4_v1` |
| target_id | `rain_peak3_in_centered5_v1` |
| classes | `["Dry","Light","Moderate","Heavy","Violent"]` |
| leads | `[0,15,30,60]` |
| model | Unique model fit and calibration identifier |
| issues | All 561 ordered pairs `[issue_epoch_seconds,[now,p15,p30,p60]]`. Each forecast contains five finite unrounded probabilities in class order, summing to one. |

The judge emits `REVIEW` or `HOLD`. Review writes `decision.json` atomically and accepts identical reruns. A loss or tie returns `rejected` before reading cutoff predictions. A winner with valid threshold evidence receives `pending_approval`. The pipeline never changes deployed probabilities or thresholds. User approval and independent review remain required before activation.

## Diagnostics

Read `by_lead` for RPS, class counts, four boundary Briers and reliability by probability decile. Each occupied bin includes its population, mean forecast and observed frequency. Probability one belongs to the last bin. `future_rain_brier` preserves the three-future-lead binary comparison. `brier.rain` includes Now.

The diagnostic calls rain at ≥0.5. It reports counts, precision, recall and F1. Onset restricts to a dry previous window. Cessation restricts to a wet previous window and calls dry at <0.5. The previous window is centered five minutes before the verifying target. Missing prior windows affect only transition diagnostics. These are observed-state slices for error analysis. No future state enters the predictor. Undefined ratios are null. None of these diagnostics can veto or qualify a challenger.

## F1 thresholds after selection

Use a gzip JSON archive for the same model on eligible out-of-training rows from `history.npz`. For an incumbent refit replace `--candidate candidate.json` with `--incumbent`. Use `--grid-replay` to fit regional thresholds for diagnostics only.

- `model`, `target_id` and `leads` match the selected submission.
- `benchmark_sha256` is the exact submission SHA-256, or the benchmark file digest for an incumbent refit. Omit it for grid diagnostics.
- `issues` lists `[issue_epoch_seconds,[p_rain_now,p_rain_15,p_rain_30,p_rain_60]]`. Use strictly increasing five-minute timestamps and unrounded rain probabilities. The first Now window must start after the last benchmark +60 window ends.
- `minutes` lists unique `[epoch_seconds,depth_mm]` readings. Omit unavailable minutes. Skip incomplete label windows.
- `holdout_start` is null or a predefined five-minute issue after six complete dry hours. For split diagnostics, fit only on targets ending before the dry gap.

Fit the inclusive F1-maximizing cutoff independently per lead on every eligible row, including the dry gap. Require wet and dry observations. Resolve ties toward the higher threshold. Retain the unmodified probabilities. A digest binds the declared archive to a submission. Reviewers must still verify the forecast process and data availability.

## December 17 retrospective replay

The deployed Phase 51 Coast archive starts December 12 after the model switch. The regional grid archive starts December 10. Both end December 17 at 06:15 UTC. The split is December 15 at 06:00 UTC. The first storm supplies most fitting positives. We had already inspected aggregate results for this week, so this is a retrospective time split. The split scores below describe the earlier fit only.

| Forecast | Lead | Fitted cutoff | Holdout F1 at 50% | Holdout F1 at fitted cutoff | False positives | Misses |
|---|---:|---:|---:|---:|---:|---:|
| Phase 51 | +15 | 10.93% | .780 | .663 | 109 | 1 |
| Phase 51 | +30 | 7.51% | .751 | .568 | 158 | 2 |
| Phase 51 | +60 | 9.09% | .564 | .481 | 201 | 8 |
| Phone grid | Now | 16.78% | .556 | .756 | 21 | 30 |
| Phone grid | +15 | 0.89% | .377 | .692 | 94 | 2 |
| Phone grid | +30 | 0.72% | .331 | .610 | 131 | 3 |
| Phone grid | +60 | 0.93% | .331 | .557 | 144 | 12 |

False positives and misses count five-minute windows at the fitted threshold. The Coast thresholds lost F1 on every lead. The grid uses a different model and improved F1 on this split, with many false positives at future leads. Publish the refit as part of the same approved release.

## Matched Coast +30 release

Run `uv run --locked python research/66-coast-transfer/decision66.py | cmp - research/unified/thresholds-v4.json`. [Phase 66](../66-coast-transfer/README.md) rescores v3, retaining its +60 blend and replacing only matched +30. Compare future submissions against v4 on the same keys.

## Historical matched Coast +60 release

Run `uv run --locked python research/65-coast60/decision65.py | cmp - research/unified/thresholds-v3.json`. [Phase 65](../65-coast60/README.md) compares against the motion-corrected incumbent, fits only the changed +60 signal and retains the earlier policies elsewhere.

## Historical horizon-specific release

Run `uv run --locked python research/64-regional/decision.py | cmp - research/unified/thresholds-v2.json`. This replays the spatial Now and Coast policies and fits the regional future cutoffs from [Phase 64](../64-regional/README.md). Historical replays read the [v1 policy](../unified/thresholds-v1.json).

## Historical release

Use this comparison to reproduce the archived v1 motion and smoothed Now policy. Keep the current policy intact. The grid archive supplies the unchanged future leads. Phase 59 replaces the old Now forecast, so its threshold uses predictions on the historical out-of-training split with the original sampling weights and the separate recent archive with unit weights. Keep the model IDs in the publisher, reader and decision table synchronized.

```sh
r=research/coast-benchmark
uv run --locked python "$r/release_thresholds.py" "$r/decisions-20261217" --spatial | cmp - research/unified/thresholds-v1.json
```

The earlier December 17 release before v1 used 17.34% for regional Now and 8.75%, 3.68%, 1.55% at +15, +30 and +60. Coast used 44.57%, 34.65% and 30.92%. See `git show ee84c44:serving/thresholds.json` for the full precision values before v1. The signal is a separate classification. It never raises the displayed probability.

## Short leads and neural hour

Run `uv run --locked python research/69-regional-release/decision69.py | cmp - research/unified/thresholds-v5.json`. [Phase 69](../69-regional-release/README.md) changes only the grid at +15 and +30. Keep the matched v4 policy.

Run `uv run --locked python research/70-dual-hour/decision70.py | cmp - research/unified/thresholds-v6.json`. [Phase 70](../70-dual-hour/README.md) changes +60 on the grid and at matched Coast. Reproduce the original benchmark and receipt-time comparisons against the serving blend.
