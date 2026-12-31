# Coast motion champion

Select `coast84_motion25` with `station_grid_coast84`. The [comparison](REVIEW.md) gives the detection and intensity tradeoffs. The production replay scored **0.06388986** versus 0.06421029 for [quarter82_spatial](../82-quarter/RELEASE.md) on the same 561 issues. Only the native incumbent forecasts change in the [benchmark](../coast-benchmark/DECISIONS.md). Its new SHA-256 is `dcd79281ade94f7c7974c13f06f84139d418c81cce5c27e00a840b026e85a768`.

Compute motion for the three future anchors from the same four scans and shared flow fields as the intermediate leads. Store the three Coast values privately in +15, +30, +60 order. For a matching station issue, use 75% of the previous fused rain probability plus 25% of motion. Keep the conditional intensity mix. Derive the timeline from the corrected anchors. Preserve Now, the rest of the grid and unmatched fallback.

## Rain decisions

Use full precision, inclusive [cutoffs](cutoffs.json). The measured thresholds come from two schedules.

| Matched Coast | Fit issues | Scope |
|---|---:|---|
| +15, +30, +60 | 782 | 656 original fitting issues plus 126 on-time December 29 issues. Exclude the 561 benchmark issues. The new thresholds are 37.5922%, 30.9238% and 30.7851%. |
| Nine intermediate leads | 1,343 | All 1,217 original [Phase 74](../74-timeline/README.md) matches plus the same 126 issues. Intermediate alert scores on benchmark dates include fitting observations. |

The December 29 extract pairs archived station probabilities with reconstructed motion. Require matching five-minute issues, all four radar receipts on time and all four target centers on that local day. Keep the extract separate from the original history. The additional 1,271 issues in the sensitivity study remain outside the fit. The 21.58% hour threshold belongs to that separate study. Keep every grid cutoff, including Now.

The release replay rebuilt 1,217 full grids. All 15,821 wet probabilities matched the reviewed values exactly. The largest absolute difference in class mass was 1.11 × 10⁻¹⁶ from floating point rounding. Python and Worker readers agreed on all 15,821 projections. The official decision against the prior reference returned REVIEW. Comparison against the new reference tied.

## Reproduce

Use the first research commit `89c8654` for the [December 29 study](README.md) and [historical comparison](REVIEW.md). Those runs need the quarter-weight incumbent, prior scorer and private archives. Keep the old reference directory. Use this release checkout for the following commands. Set HISTORY to the same Coast history, OUT to the December 29 extract directory and WORK to the private comparison directory containing extra.npz and review. Keep all issue-level outputs outside Git.

```sh
set -eu
umask 077
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
r=research/84-dec29
b=research/coast-benchmark
uv run --locked python "$r/native84.py" "$HISTORY" "$WORK/native84.npz"
uv run --locked python "$r/readers84.py" "$WORK/review" "$WORK/native84.npz"
uv run --locked python "$r/release84.py" --refit "$HISTORY" "$WORK/native84.npz" "$OUT/coast-dec29.npz" "$WORK/extra.npz" "$WORK/review" "$WORK/submission84.json" > "$WORK/fit84.json"
cmp "$WORK/fit84.json" "$r/cutoffs.json"
uv run --locked python "$r/release84.py" | cmp - serving/thresholds.json
uv run --locked python "$b/freeze_rate.py" "$HISTORY" --incumbent "$WORK/submission84.json" --data "$WORK/release"
uv run --locked python "$b/rps_score.py" "$WORK/submission84.json" --data "$WORK/release"
```

The reference uses the native class probabilities from the reader. Preserve the earlier signed-off evidence separately. Resolve any platform-dependent numerical drift before changing a digest.

## Activation and rollback

A PR does not activate the forecast. After review, CI and merge, follow the [coordinated migration](../../serving/UNIFIED.md). Use a fresh issue, private grid revision `regional-grid-coast84` and Worker key `champion-coast84`. Keep the previous Worker, key, private snapshots, schedule and receipt available for rollback. Check the public and private projections, a signed-out browser and a newer scheduled issue. Restore the previous release together if verification fails. Never relabel an old grid or republish an existing issue.
