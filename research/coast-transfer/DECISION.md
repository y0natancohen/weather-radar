# December 17 spatial decision

Recommend the motion-aware Coast hybrid and smoothed Phase 59 Now for review. Keep the regional future forecasts unchanged. [Eight experiments](EXTENSIONS.md) and the [Coast decision](decision/coast.json) use the centered five-minute target. This study does not activate either product.

## Prediction quality

On the 561 v2-centered keys from November 26 to December 6 in the [Coast history](../coast-history/README.md), equal-lead Brier fell from 0.121991 to 0.120410. This is a 1.30% gain. +15 rain starts regressed from 0.311482 to 0.351620, and wet-only error rose in each of four storm groups. The date-resampled interval includes zero. Removing Kfar retained the ranking. These comparisons reuse data inspected during development.

Experiment 6 selected the newest complete sequence of four consecutive five-minute IMS scans received by issue. The newest scan may be 10, 15, 20 or 25 minutes old. Project extra steps to keep the target fixed. Do not use later revisions. If no sequence qualifies, the policy retains Phase 51 and records this outcome. Corrupt inputs fail replay. The v2-centered replay assumes ten-minute scans throughout. To distinguish acquisition policies we used recorded radar arrivals for December 12–17.

We checked all 1,236 Phase 51 forecasts against the archived model inputs and the [December 17 release](../coast-benchmark/DECISIONS.md). The [age record](decision/availability.json) lists issue seconds and newest eligible scan age in minutes. Counts at each age were 569, 350, 172 and 67. Another 78 issues retained Phase 51. This policy uses the existing receipt archive. The underlying Phase 51 producer also uses direct observations. We cannot reconstruct all direct receipt times.

| Acquisition policy | +15 | +30 | +60 | Mean |
|---|---:|---:|---:|---:|
| Phase 51 | .044955 | .052055 | .071392 | .056134 |
| Motion, only 10-minute scans | .043483 | .051864 | .071514 | .055620 |
| Motion, complete sequences through 25 minutes | .042187 | .051900 | .071209 | .055099 |

The selected policy improved 1.84% across 3,672 eligible pairs. [Wet-only Brier changes](decision/comparison.json) were −.000862, +.004684 and +.005775 across groups of 68, 3 and 318 wet pairs. A missing gauge minute or more than six hours between wet readings starts a new group. The replay informed the age choice.

For regional Now, average Phase 59 probabilities over a 25×25 patch with Gaussian width one pixel. Leave conditional intensity shares unchanged. [The full comparison](now_replay.json) improved weighted historical error from .027948 to .027480 on 2,669 issues and recent error from .029167 to .028682 on 791 issues. Pooled error fell 1.67% to .027632. The original sampling weights apply only to the historical cohort. These samples verify one gauge. They cannot establish a gain at other locations.

## Rain signals

For this historical decision Brier alone ranked probabilities. Use the full-precision per-product F1 cutoff with an inclusive comparison. Preserve the predicted probability. The December 15 06:00 UTC split has a six-hour dry gap. Each holdout score below uses the earlier fit. The separate release thresholds use all eligible rows including the gap. This is a retrospective split.

| Coast lead | Phase 51 holdout F1 | Motion holdout F1 | Motion holdout precision / recall | False alarms / misses | Release cutoff |
|---|---:|---:|---:|---:|---:|
| +15 | .663 | .709 | .554 / .982 | 86 / 2 | 57.486% |
| +30 | .568 | .568 | .399 / .981 | 158 / 2 | 37.536% |
| +60 | .481 | .470 | .313 / .943 | 217 / 6 | 33.570% |

At the full refit, Coast +15 had 35 false alarms and 32 misses, against 59 and 19 for Phase 51. The weighted Now refit at 11.306% yielded F1 .755, precision .699, recall .821, 156 false alarms and 79 misses. The prior weighted refit had 129 false alarms and 98 misses. Refit metrics describe in-sample decisions only.

## Reproduction

Start with the [verified issue keys](README.md#reproduction) and run [the extensions](EXTENSIONS.md#uncertainty-and-reproduction). On the ledger host, pipe export59.py with --capture coast and --capture now into separate private gzip files. Keep images, manifests and input records outside Git. For the historical Now manifest, serialize the first return value of Phase 32 radar.inventory() with JSON default=str after checking for conflicts. Use a checkout containing the archived radar collection.

Set DATA to the parent of v2-centered and OUT to a private run directory. The submitted forecast digest covers the uncompressed CSV. The repository stores a gzip copy. The receipt-based decision archive carries that exact digest.

```sh
s=research/coast-transfer
b=research/coast-benchmark
uv run --locked python "$s/candidate.py" "$DATA/v2-centered" "$PANEL" "$COAST_LEDGER" "$OUT/candidate"
uv run --locked python "$b/promote.py" --data "$DATA" --candidate "$OUT/candidate/predictions.csv" --archive "$OUT/candidate/coast.json.gz" --output "$OUT/decision"
cmp "$OUT/decision/decision.json" "$s/decision/coast.json"
uv run --locked python "$s/now_replay.py" "$MANIFEST" "$NOW_LEDGER" "$OUT/now"
uv run --locked python "$b/release_thresholds.py" "$b/decisions-20261217" --spatial
```

Keep the original Phase 51 benchmark intact for reproduction. On approval, use the verified winning CSV as the new reference for subsequent comparisons. Publish the model readers and decision table together.
