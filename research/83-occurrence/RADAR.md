# Where was the echo?

**At +60, the issue-time projection often put rain nearby while leaving the gauge clear.** The same pattern appears during many dry windows. A wider search finds more echoes but cannot tell which will reach the ground at Coast. Motion and growth are plausible contributors. These observations cannot assign a cause to each miss.

[Code](radar.py) · [Tracker history](../62-radar-tracking/RESULTS.md) · [Earlier motion comparisons](../73-motion/README.md) · [Released replay](../82-quarter/replay82.py)

## What the radar could see

The four matched scans end 25, 20, 15 and 10 minutes before issue. Every quartet matched the release bytes and the [observation bank](../coast-history/README.md). Every Cutoff fit quartet arrived by issue. Benchmark uses the historical schedule with unknown receipts. The final scan age has no within-panel variation. At +60 the model looks 70 minutes ahead of that scan, versus 25 minutes at +15. Local speed and bearing describe radar patterns, not surface wind. One pixel near Coast spans about 0.611 km on the IMS Mercator overlay.

To separate echo transport from probabilities, run the Phase 62 Lucas–Kanade tracker on the final three masks. Hold its spatially varying velocity field fixed, sample it every five minutes along back trajectories from each destination and interpolate the most recent mask and rank. A transported mask of at least 0.5 counts as an echo. This diagnostic omits blur, growth correction and the learned rain models. Time tolerances use only issue-time projections. All future scans, observed gauge values and reconstructed paths serve verification only.

**On the same 21 Benchmark Heavy+ verification times**, evidence weakens as the forecast looks farther ahead. The +60 issue precedes the +15 issue by 45 minutes. Changing lead also changes the scan sequence, model, smoothing width and cutoff. These data cannot isolate those effects by comparing leads alone. The cutoff fit has no Heavy+ times covered by all three anchors.

| Benchmark, common targets only | +15 | +30 | +60 |
|---|---:|---:|---:|
| Exact pixel echo projected | 17 | 14 | 9 |
| Mean weighted projected coverage | .801 | .633 | .421 |
| Mean weighted projected rank | 4.21 | 2.49 | 1.21 |
| Matched rain signals | 18 | 17 | 11 |

### Tolerance checks on every missed Heavy+ forecast

The first three evidence columns are mutually exclusive. The 5-pixel radius is about 3.1 km and 12 pixels about 7.3 km. Time counts an echo at the target pixel at ±5 or ±10 minutes when the exact projection was clear. Union combines this time criterion with the inner off-center radius. Verified restricts the union to cases with an actual echo at the exact gauge pixel at target time. The last column applies the union to correctly silent dry forecasts. It shows the additional false alarms from blindly alerting on the union. Overlapping windows share storms.

| Issue role | Lead | Misses | Exact | Off center ≤5 px | >5 to 12 px | Time | Union | Verified | Dry union / correct dry |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Benchmark | +15 | 9 | 4 | 2 | 3 | 3 | 3 | 2 | 157 / 403 |
| Benchmark | +30 | 12 | 2 | 8 | 1 | 4 | 8 | 6 | 162 / 388 |
| Benchmark | +60 | 25 | 1 | 13 | 10 | 9 | 16 | 13 | 119 / 372 |
| Benchmark | All | 46 | 7 | 23 | 14 | 16 | 27 | 21 | 438 / 1,163 |
| Cutoff fit | +15 | 1 | 0 | 1 | 0 | 1 | 1 | 1 | 71 / 581 |
| Cutoff fit | +30 | 4 | 0 | 4 | 0 | 1 | 4 | 3 | 52 / 568 |
| Cutoff fit | +60 | 5 | 0 | 4 | 0 | 3 | 4 | 3 | 57 / 565 |
| Cutoff fit | All | 10 | 0 | 9 | 0 | 5 | 9 | 7 | 180 / 1,714 |

The 21 and 7 are consistent with displacement or timing error. They do **not** prove the displaced echo was the cell that produced the rain. The union also appears on 15/67 and 3/15 detected Heavy+ forecasts. Of all misses, 44/46 and 9/10 had some projected echo within 12 pixels. Only 23/46 and 7/10 had projected rank ≥5 there. A weak or absent projection can reflect decay, growth, the scan product, motion error or a cell outside the search.

All 138 Heavy+ windows have target-time radar. The exact verifying pixel showed echo for 34/46 missed and 49/67 detected Heavy+ windows on benchmark rows, 8/10 and 11/15 on cutoff fit rows. Searching within 5 pixels raises those counts to 45/46 and 67/67, 10/10 and 15/15. The single scan and centered gauge window measure different spatial and temporal supports. These counts do not demonstrate a geolocation or timestamp bug.

### The +60 controls

Means below use the same issue-time processing for each outcome. Coverage and rank use the Phase 62 normalized Gaussian on a 25×25 patch with standard deviation (lead + 10) / 10 pixels. Growth is the weighted change in radar rank at the backtracked source since the preceding scan, compensating for one more motion step. Separation is the distance between the source pixels predicted by unperturbed mask and rank trackers. Spread is the population standard deviation of coverage over ten paths.

| Issue role | Outcome | N | Coverage | Rank | Growth | Separation, px | Spread | Local speed, km/h |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Benchmark | Heavy+ miss | 25 | .162 | .458 | .099 | 2.34 | .103 | 37.3 |
| Benchmark | Heavy+ hit | 13 | .586 | 1.758 | .009 | 4.46 | .143 | 34.1 |
| Benchmark | Other wet miss | 65 | .169 | .486 | .031 | 3.42 | .106 | 38.3 |
| Benchmark | Other wet hit | 48 | .551 | 2.029 | .158 | 4.19 | .125 | 31.2 |
| Benchmark | False alarm | 38 | .382 | 1.244 | .122 | 3.78 | .123 | 32.3 |
| Benchmark | Correct dry | 372 | .070 | .186 | .014 | 4.21 | .058 | 39.5 |
| Cutoff fit | Heavy+ miss | 5 | .169 | .577 | .083 | 2.57 | .115 | 30.4 |
| Cutoff fit | Heavy+ hit | 3 | .234 | .856 | .230 | 3.62 | .085 | 20.7 |
| Cutoff fit | Other wet miss | 12 | .149 | .482 | .017 | 3.17 | .075 | 34.9 |
| Cutoff fit | Other wet hit | 28 | .650 | 2.870 | .101 | 3.44 | .111 | 20.7 |
| Cutoff fit | False alarm | 43 | .565 | 2.334 | .037 | 2.70 | .123 | 22.5 |
| Cutoff fit | Correct dry | 565 | .028 | .084 | −.007 | 4.78 | .021 | 21.1 |

The heavy misses resemble lighter misses more than heavy hits. Rank and mask disagreement is smaller on heavy misses than hits in both samples. Neither high disagreement nor a single sign of recent growth is a reliable retrospective flag. The two trackers can agree and both miss subsequent changes.

## Verification scans and possible cell development

For every Heavy+ window start at the actual target pixel. Re-estimate mask flow from the latest three observed scans at every five-minute step backward to the original final input. Stop at missing support. Compare the inferred origin at that input time to the forecast origin computed with fixed flow. The retraced path uses future observations and is never a predictor.

* All Benchmark paths, all 15 Cutoff fit hits and 6/10 Cutoff fit misses were complete. At +60, the retraced origin differed by more than five pixels for 9/25 Benchmark misses and 2/13 hits. Six of those nine misses had echo both at the verifying pixel and within five pixels of the retraced source. No +15 or +30 Benchmark miss crossed that distance. Neither did any of the six complete Cutoff fit misses. These paths may correspond to different cells.
* Flag possible development if the observed target rank is at least 5 and **two consecutive scans** on or after issue show no echo within five pixels of the retraced path. Rank 5 follows the earlier [landmark study](../62-radar-tracking/VECTORS.md) as a radar contrast check. It has no calibrated correspondence to Heavy+. Two Benchmark misses (+30 and +60) for **one verification time** meet the rule. No complete Cutoff fit miss and no hit in either role meet it.
* Shrinking the quiet radius to two pixels flags six Benchmark misses, one Cutoff fit miss and one Benchmark hit. Expanding it to twelve flags none. This check can miss development inside a broad rain band and can confuse a track switch with new growth. The available scans cannot distinguish physical genesis, convective growth and changes in radar visibility with confidence.

## Age and motion sensitivity

Compare mean squared error of projected coverage against a binary target-time radar echo on common scan support. The 15-minute and hypothetical 5-minute versions shift the three-scan input by one step and correct extrapolation time. The 5-minute version needs unavailable evidence. No such scan arrived by issue on cutoff fit rows. Benchmark has unknown arrival. The five paths keep the original vector, scale speed to 85% or 115%, or rotate by ±10°. The ten-path average adds the same variants from rank flow. No gauge outcome enters these transformations. The [Phase 62 spread test](../62-radar-tracking/RESULTS.md) previously lost independent overlap. This check isolates whether the inputs offer any improvement on the current matched calendar before assessing their value in rain models.

| Echo diagnostic | Benchmark +15 | +30 | +60 | Cutoff fit +15 | +30 | +60 |
|---|---:|---:|---:|---:|---:|---:|
| Common rows | 559 | 557 | 557 | 646 | 648 | 646 |
| Older mask, 15 min | .11702 | .16737 | .17330 | .04495 | .05022 | .07001 |
| Mask, 10 min | .11531 | .15329 | .16692 | .04069 | .04863 | .06671 |
| Hypothetical mask, 5 min | .11015 | .13429 | .16352 | .03772 | .04530 | .06510 |
| Rank, 10 min | .11774 | .15306 | .17000 | .04338 | .04873 | .06695 |
| Mask, five paths | .11153 | .14761 | .16320 | .03956 | .04715 | .06494 |
| Mask and rank, ten paths | .11202 | .14676 | .16407 | .04061 | .04707 | .06460 |

The five-path +60 difference versus fixed mask ranges from −.00845 to −.00082 on benchmark rows and −.00229 to +.00026 on cutoff fit rows when omitting each original group. The Cutoff fit result can reverse. These are radar measurements only. A better radar average does not establish better gauge probabilities, RPS or decisions. No official rain rows were excluded.

## Reproduce offline

Use the Phase 82 private replay folder as Q, the pinned consolidated archive as HISTORY and a fresh ignored output directory as D. Generate experts.npz there before the examples step. Run from the worktree root.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p "$D"
for mode in extract backward check summary examples; do
    set -- "$Q" "$HISTORY" "$D/radar.npz"
    if [ "$mode" != extract ]; then set -- "$@" "--$mode"; fi
    uv run --locked --offline python research/83-occurrence/radar.py "$@" || exit 1
done
```

The archive uses the matched issue order in Coast history and +15/+30/+60 columns. Extraction checks the Coast history digest, matched issue times, per-image hashes and release jobs. Rank-flow coverage agrees with the stored matched feature to 2.2×10⁻¹⁵. Checks cover geometry, threshold equality, blank fields, ordering, path endpoints, missing images and consistency of the ensemble.

* `age` uses minutes and `receipts` uses UTC seconds with −1 for unknown. `v_x` is east and `v_y` south in pixels per five minutes. Bearing points clockwise from north toward motion and is undefined at zero speed. `nearest_now` searches the latest cropped scan. `nearest`, `dx` and `dy` locate projected echo in the 25×25 patch and are undefined for no match. `source_dx` and `source_dy` locate the upstream sampling point.
* `pure`, `rank_flow`, `mask_ensemble`, `ensemble` and `spread` use weighted coverage. `wide` uses uniform coverage in a 12-pixel disk. `local_rank` and `local_growth` use a stationary five-pixel disk. `timed` stores five unshifted and shifted point projections from −10 to +10 minutes in order. Motion members use mask then rank, with original, slower, faster and two rotations for each.
* `obs_*` and the entire `radar_work/backward.npz` file are verification only. The trace stores UTC, two relative coordinates, exact rank and rank maxima in 2-, 5- and 12-pixel disks from target back to scan. Undefined samples remain NaN. Thumbnails show a 3×3 maximum every two pixels with 255 for a missing observed image. They are not the quantitative fields. The center of each map is the gauge. Peripheral trajectories beyond the input crop use the original edge replication.
* `radar_work/examples.png` contrasts the highest-probability Heavy+ hit across the +60 roles, the closest Benchmark miss and the lowest-probability miss from each panel. The selection intentionally illustrates extremes. It cannot estimate their frequency.
