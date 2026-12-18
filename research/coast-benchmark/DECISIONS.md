# Prepare F1 thresholds for a champion

Use `score.py` for experiments. Use `promote.py` for every Coast promotion review. Supply the exact probabilities that would be served, including any probability calibration fitted before benchmark scoring. A strictly lower equal-lead Brier score on the verified v2-centered rows qualifies a challenger for review. Ties and losses return `rejected` without fitting anything. Replay the winner on available later data to produce a matching forecast archive. Approval and activation remain separate.

Run from the checkout root. Set DATA to the parent of the frozen v2-centered directory. The checked-in archives contain only probabilities at the public Coast gauge and minute readings, without phone positions or observations.

```sh
r=research/coast-benchmark
f=$r/decisions-20261217
uv run --locked python "$r/promote.py" --data "$DATA" --incumbent \
  --archive "$f/coast.json.gz" --output .radar-week/decisions/phase51
uv run --locked python "$r/promote.py" --grid-replay \
  --archive "$f/grid.json.gz" --output .radar-week/decisions/phone
uv run --locked python "$r/promote.py" --data "$DATA" --candidate predictions.csv.gz \
  --archive later-forecasts.json.gz --output .radar-week/decisions/challenger
```

The command writes decision.json atomically. Repeating an identical run is safe. Choose a new run directory if inputs or results change. Attach the decision report to the promotion review. Match the model, forecast submission and archive digests before approval. When changing the official incumbent, update the approved benchmark reference for subsequent comparisons. The command never changes a served probability, deploys a warning or replaces the official incumbent.

## Archive contract

Use gzip-compressed JSON with the following fields. See the two frozen examples above.

- `target_id` must match research/rain_target.py. Supply a unique `model` string for the frozen fit and probability calibration.
- `benchmark_sha256` is the SHA-256 of the submitted forecast file, including compression. The grid diagnostic omits this field. The producer must use the same frozen predictor on the benchmark and later issues. A digest binds the declaration to a submission but cannot verify the forecasting process itself.
- `leads` lists 15, 30 and 60 minutes in order. Grid replay also includes 0 first.
- `issues` lists [issue epoch seconds, array of unrounded rain probabilities in lead order]. Use strictly increasing five-minute timestamps. Exclude other model revisions. For Coast, all issues must follow the final benchmark label window.
- `minutes` lists [epoch seconds, millimeters] at the gauge. Omit missing readings. Only five complete readings centered on the target yield a label.
- `holdout_start` is an issue timestamp fixed before analyzing performance. Require six complete dry hours immediately before it. Fit only on issues whose last label ends before that break. The holdout starts at the split. Use null if no split is available. The full refit requires wet and dry labels per lead.

The exact sweep sorts probabilities once per lead and tests each distinct value, including all equal probabilities together. A positive decision uses p ≥ threshold. On equal F1 choose the higher threshold to reduce extra alarms. The report retains full precision. Keep the historical split diagnostic separate. Refit release_threshold on all eligible rows including the dry gap. The refit scores describe the fit only. F1 does not enter the Brier score.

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

Run `uv run --locked python research/70-dual-hour/decision70.py | cmp - serving/thresholds.json`. [Phase 70](../70-dual-hour/README.md) changes +60 on the grid and at matched Coast. Require both frozen and later comparisons against the serving blend in addition to the packaged benchmark.
