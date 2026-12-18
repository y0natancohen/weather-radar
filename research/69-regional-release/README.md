# Phase 69 · Short-lead regional release

Select both regional occurrence changes by weighted Brier. The [decision](decision.json) reconstructs each comparison against v4. This selects the implementation for review. Activation requires approval and the [release checks](../68-transfer/PROMOTION.md).

| Regional lead | Brier | Precision | Recall | F1 | False alarms | Misses |
|---|---|---|---|---|---|---|
| +15 | .025833 → .024710 | .7391 → .7217 | .7537 → .7537 | .7463 → .7373 | 108 → 118 | 100 → 100 |
| +30 | .032680 → .031807 | .4164 → .4545 | .8466 → .6986 | .5583 → .5508 | 433 → 306 | 56 → 110 |

These are paired weighted counts and validation-only alert cutoffs. On 3,551 issues per lead the equal-lead mean including unchanged +60 fell from .035280 to .034615. Historical sampling weights and unit-weight receipts sum to 6,364 per lead. The final inclusive F1 cutoffs use **all 6,272 eligible out-of-training issues** per changed lead including validation and gap rows. Use .3010741730082093 at +15 and .15644919597714851 at +30. The refit counts in the receipt reuse outcomes and cannot estimate future alert performance.

## Limits

- The regional comparison scores the Coast location before station fusion. [Original transfer results](../68-transfer/README.md) include onset, continuation, clearing, very dry calls, storm omissions and other sites. The new extract covers 269 issue slots through Unix second 1797576895. Only 86 have all four scans available by issue time. All 86 have matching Coast forecasts and complete centered readings at each lead. All verified dry. Only 28 overlap the 67 additional issues used by Phase 66. Never impute missing or late scans.
- On 885 receipt issues Brier worsened at both leads (.029530 → .030058 and .036518 → .037594). Unweighted pooled Brier worsened at +30 (.045773 → .046404). On the 561 frozen [fallback rows](results.json), +15 improved .108506 → .094678 while +30 worsened .120181 → .120923. These overlapping samples cannot be added to the pooled sample.
- [Diagnostics](diagnostics.json) show lower five-class ranked probability score and lower ten-bin calibration error at both leads. The +30 mean dry bias grew. All paired 95% intervals include zero over 5,000 storm/day draws. Keep the 86 dry additions in the last historical cluster for this sensitivity check. The +60 neural comparison here is exploratory.
- No new provider requests. Apply 75% three-seed neural and 25% Phase 64 at +15. At +30, mix onset and continuation probabilities using the radar gate. Preserve the four conditional intensity shares. Keep Phase 59 Now and Phase 64 +60. The private grid carries the original +30 probability for one pixel. Use it only for a matched Coast blend and remove it before publication. All matched probabilities and cutoffs stay on v4.
- Replaying 561 full grids preserved the shares and the +60 probabilities. The historical reconstruction stores local ranks at reduced precision. With the same nine-cell means, point and grid calculations agreed within 1e-8. No comparison crossed a release cutoff. Point and grid inference reduce contiguous feature vectors in the same order. Decision replay rejects even a one-bit difference that changes an alert on the eligible panel.

## Replay

Run the decision with the checked-in evidence. If rebuilding the evidence in a clean worktree, use the [original inputs](../68-transfer/README.md#reproduce), frozen v2-centered directory V2 and the private receipt export LEDGER identified by its digest in results.json. Each radar tuple contains observation time, receipt time and SHA-256. Images map digests to base64. Coast minutes use observation time, receipt time and amount. Coast issues pair issue time with the three probabilities. The export ends at until. Require unique observations for this extract.

```sh
set -eo pipefail
R=research/69-regional-release
uv run --locked python -m unittest discover -s "$R"
uv run --locked python "$R/decision69.py" | cmp - research/unified/thresholds-v5.json
```

For the following rebuild at the short-lead revision, compare against serving/thresholds.json there. Run with one thread per math library.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
O=.radar-week/69
mkdir -p "$O"
uv run --locked --with scikit-learn==1.7.2 python "$R/export.py" "$D"
uv run --locked python "$R/receipts.py" "$LEDGER" "$O/latest.npz"
uv run --locked python "$R/frozen.py" "$V2" "$O/frozen.npz"
uv run --locked python "$R/evaluate.py" --panel "$D" --latest "$O/latest.npz" --frozen "$O/frozen.npz" --data "$V2" | cmp - serving/thresholds.json
uv run --locked python "$R/diagnostics.py" --panel "$D" --latest "$O/latest.npz"
```
