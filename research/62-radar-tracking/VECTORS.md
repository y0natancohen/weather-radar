# Does the motion point the right way?

The endpoint study measures the motion of radar patterns. A moving reflectivity centroid can shift when rain grows or fades. It cannot establish the true wind. This study uses no gauges or downstream outcomes.

## Reference construction

- Synthetic paths move a textured blob, a band and a 65×65 patch from February 5, 2024. For each texture use zero displacement and eight bearings at 0.5, 2 and 5 pixels per scan. Render the four past frames from a common source to avoid cumulative blur. A second set covers weak texture, acceleration, rotation, opposing velocities, an exit, stationary growth and fading, a split and disappearance. End the last two identities at the first ambiguous frame. Keep full positions, visibility encoded as NaN and each estimated path in the private synthetic archive.
- For observed landmarks use the strict [radar blocks](inventory.json). Divide events into thirds by maximum active area. Draw up to 12 events, rotating across thirds with seed 62. Within each draw up to five eligible origins at least 30 minutes apart. Require a rank ≥5 component of ≥9 pixels with centroid in the middle 130 square. Exclude widths or heights above 64 pixels. Use eight neighbors.
- Store and hash predictions before reading verification sequences. Separately link all eligible components in adjacent observed frames within 14 pixels using Dice overlap after aligning their rounded centroids. Require ≥0.55 overlap and at least 0.10 margin to any runner-up in both directions. Use no predicted velocities, motion priors or manual edits. Stop a track on ambiguous identity, edge clipping, loss of support or missing frames. This proxy can confuse similarly shaped neighbors, miss fast movers, exclude changes in shape and prefer long-lived echoes. Counts of lost links cannot establish physical dissipation.
- March each forward field from the same observed centroid at S. Stop outside the raster. Convert east/north distances using inverse IMS Mercator latitude, longitude at mean latitude and a 6,371 km spherical Earth. Direction is clockwise from north. Score the wrapped error only for net movement of at least two pixels. A missing or stationary prediction fails the 30° test. Exclude undefined angles from quantiles. Report slow tracks separately.
- [vectors.json](vectors.json) records endpoint percentiles in pixels and km, angle percentiles, mean path error in pixels, speed bias and MAE in m/s, and mean signed along and cross errors in meters (positive ahead and right). Equal-event endpoint error averages within-event medians. Bootstrap the paired event gains against LK with 5,000 draws, seed 62. Each draw uses only events with paired estimates. Report coverage separately. Numeric gates follow [the protocol](PROTOCOL.md). Independent direction labels remain a separate requirement.
- Minutes in the file count from the last scan. For issue +15/+30/+60 add scan age. Ages 10, 15, 20 and 25 minutes map to rows 25–40, 40–55 and 70–85. This is an age stress test. No historical receipt timing is inferred.

## Blind visual audit

Two agents separately read the first displacement on 12 development contact sheets with no future markers or prediction overlays. Each sheet uses the first sampled origin with an uninterrupted 15-minute sequence in its event and one seeded random starting core. Both agents saw aggregate results before this audit. These are model readings, without human adjudication. They cover fewer than the planned 20% of tracks. The audit cannot certify direction.

| Sheet | Reader A Δx,Δy | Reader B Δx,Δy | Proxy link |
|---|---|---|---|
| 01 | 3,1 | 3,2 | lost |
| 02 | 2,−1 | 2,0 | lost |
| 03 | — | — | lost |
| 04 | 1,3 | 2,2 | 2.0,0.8 |
| 05 | 4,−2 | 4,−2 | ambiguous |
| 06 | 2,1 | 3,1 | 1.8,0.6 |
| 07 | 2,2 | 2,2 | 1.9,2.0 |
| 08 | 5,0 | 8,1 | lost |
| 09 | — | — | lost |
| 10 | −4,5 | 0,3 | lost |
| 11 | — | −4,−10 | lost |
| 12 | 3,0 | 3,0 | 3.5,−0.2 |

Nine sheets had two readings. Their median separation was one radar pixel. Sheets 01, 02, 04, 08 and 10 exceeded two pixels or 15° of disagreement. On reinspection the tiny or changing core makes precise displacement ambiguous in those five cases. The proxy linked four of nine jointly identified cores. This high attrition limits inference, particularly at long leads. Keep all automatic scores unchanged.


On the three strict confirmation sheets the readers gave (−1,0) versus (−1,−1), (2,6) versus (2,6), and (11,−8) versus ambiguous. The first reading covers under two pixels, so a direction angle would be unstable. The last sheet shows no clear agreement on which cell to follow. Only the first link survived automatically. During selection one reader also reviewed ten sheets. Of eight readable starts, five had automatic links and one disagreed by more than two pixels. The review did not change labels or thresholds.

## Known paths

All seven methods faced the same 87 synthetic tracks. The table reports mean 15-minute translation errors in pixels.

| Pixels per scan | LK | Rank LK | Farnebäck |
|---|---:|---:|---:|
| 0 | 0 | 0 | 0 |
| 0.5 | 0.265 | 0.069 | 0.854 |
| 2 | 0.192 | 0.093 | 0.517 |
| 5 | 0.123 | 0.071 | 0.469 |

Rank LK does well on a single translation and can fail on competing motions. In the opposing case a blob moved nine pixels east and a separate band moved nine pixels west in 15 minutes. Rank LK sent both west. Mean errors were 9.000 pixels for rank LK, 5.062 for mask LK and 0.0002 for Farnebäck. In a follow-up control, reversing only the band's direction made both echoes move east. Rank LK then missed by less than 0.001 pixel. Farnebäck in turn missed the 25-minute crop exit and averaged 38.59 pixels error by 70 minutes at five pixels per scan. LK and rank LK caught the exit. Their corresponding 70-minute translation errors were 0.64 and 0.34 pixels.

A rotating target produced 15-minute errors of 2.75 pixels for LK and 4.13 for rank LK. Acceleration produced 3.50 and 3.61. pySTEPS warned about singular matrices in outlier detection on nine fixtures, including stationary scenes. The fields remained finite. [Tests](test_vectors.py) check exact integer shifts, a half-pixel centroid within 0.1 pixel, crop exits, angular wrap, split/disappearance behavior and censoring. Split and vanished cores supply no direction score after identity loss.

## Observed cores

The sampled study covered 226 starting cores in 50 development origins, 164 in 50 selection origins and 34 in 11 strict confirmation origins. The comparison below uses equal-event mean of median endpoint errors in km. All leads count from the latest radar scan.

| Minutes | Selection moving / events | LK | Rank LK | Confirmation moving / events | LK | Rank LK |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 62 / 10 | 0.826 | 0.826 | 12 / 2 | 1.180 | 1.076 |
| 10 | 31 / 9 | 1.424 | 1.456 | 9 / 3 | 1.268 | 1.206 |
| 15 | 25 / 8 | 2.981 | 2.948 | 4 / 3 | 2.309 | 1.696 |
| 25 | 7 / 4 | 2.884 | 2.686 | 1 / 1 | 2.511 | 1.978 |
| 40 | 4 / 3 | 9.213 | 8.104 | 0 / 0 | — | — |
| 70 | 1 / 1 | 18.153 | 14.428 | 0 / 0 | — | — |

In development rank LK improved 25/40/70-minute errors from 4.26/5.60/13.42 to 4.10/5.37/11.41 km on 13/6/1 moving tracks. None supported a trusted direction change. Only four moving tracks survived 15 minutes in confirmation. All four were within 30° for both LK and rank LK. The guarded variant matched LK there. Rank LK was the exploratory alternative and guarded LK the unrestricted short-lead field challenger. The [frozen product comparisons](freeze.json) kept the LK center path across leads.

## Additional 15-minute sampling

After seeing sparse survival, we repeated the study on all eligible quarter-hour origins with the same initial core criteria. These cases overlap the sample. The diagnostic covers LK, rank LK and temporal smoothing in development and selection. In confirmation use LK, rank LK and guarded LK. The extension to longer leads uses the same frozen paths. All these comparisons are retrospective. No selection or changes to the confirmation choices follow.

Dense development covered 1,485 origins and 7,590 initial cores. At 10, 15 and 25 minutes rank LK improved equal-event error by 8.3%, 9.7% and 9.6%. The respective 95% gain intervals in km were −0.02 to 0.40, −0.07 to 0.80 and −0.13 to 1.30. Each included zero. At 25/40/70 minutes 487/176/31 moving tracks survived across 11/8/5 events. At 25 minutes LK and rank LK had 4.51 and 4.08 km errors, at 40 minutes 5.68 and 5.53, and at 70 minutes 10.14 and 9.58. pySTEPS also flagged a singular matrix during this replay. No nonfinite flow was accepted.

Dense selection covered 449 origins and 1,855 starting cores. A positive gain favors rank LK.

| Selection minutes | Moving / events | LK km | Rank LK km | 95% paired gain in km | Within 30° (%), LK / rank |
|---:|---:|---:|---:|---:|---:|
| 5 | 763 / 10 | 1.015 | 1.014 | −0.082 to 0.064 | 83.6 / 84.5 |
| 10 | 471 / 10 | 1.478 | 1.573 | −0.457 to 0.132 | 84.1 / 83.4 |
| 15 | 292 / 10 | 3.789 | 3.680 | −0.102 to 0.352 | 86.0 / 86.0 |
| 25 | 128 / 7 | 3.931 | 3.753 | −0.087 to 0.464 | 89.8 / 90.6 |
| 40 | 41 / 6 | 8.733 | 7.980 | 0.210 to 1.231 | 87.8 / 87.8 |
| 70 | 5 / 3 | 14.482 | 12.624 | −3.076 to 4.927 | 60 / 80 |

The 40-minute interval favors rank LK on six events. This falls short of the ten-event criterion. At 5 minutes the 60 slow tracks had median predicted movement of 2.97 pixels with LK and 2.74 with rank LK. For issue +60 with scans aged 10, 15, 20 and 25 minutes, moving tracks in selection fell from 5 to 3, 1 and 1. The last track missed the 30° limit with both methods at 80 and 85 minutes. Different age groups have different survivors. Their error differences cannot isolate latency.


Dense confirmation covered 118 quarter-hour origins and 344 starting cores. The apparent 15-minute advantage for rank LK in the small sample reversed. Only three events contributed. One altered path accounted for the guarded variant's 10- and 15-minute gains. Removing its event leaves zero gain at both leads.

| Confirmation minutes | Moving / events | LK km | Rank LK km | Guarded LK km | LK within 30° | Rank within 30° |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 134 / 3 | 0.501 | 0.513 | 0.501 | 89.6% | 90.3% |
| 10 | 81 / 3 | 1.479 | 1.737 | 1.252 | 91.4% | 91.4% |
| 15 | 49 / 3 | 2.282 | 2.864 | 1.839 | 93.9% | 93.9% |
| 25 | 20 / 3 | 1.865 | 1.899 | 1.865 | 95.0% | 95.0% |
| 40 | 5 / 2 | 3.876 | 3.695 | 3.876 | 100% | 100% |
| 70 | 0 / 0 | — | — | — | — | — |

At 15 minutes LK had speed MAE 1.59 m/s, speed bias +0.23 m/s and p90 error 4.20 km. Rank LK had MAE 1.69 m/s, bias +0.38 m/s and p90 error 3.88 km. At 25 minutes LK and rank LK both met the angle tolerance on 19 of the 20 moving tracks. At 40 minutes they both did so on five out of five. Surviving identities heavily select the sample. This cannot establish the accuracy of arbitrary echoes or provide a 70-minute direction estimate.


## Decision and reproduction

Retain mask LK for direction. The synthetic translation gains for rank LK did not hold consistently on independent storm blocks. No interval and coverage result passed all confidence conditions, even before requiring independent human landmarks. Use the full spatial scorecard for field comparisons through 70 minutes.

Run from the repository root after the [archive, inventory and split steps](README.md#reproduce). Run the commands serially. Each invocation updates its own entries in `.radar-week/62/results/vectors.json`. Compare that file with the [published scorecard](vectors.json). The script saves tracks, forecasts and blind sheets under `.radar-week/62/vectors/`.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
script=research/62-radar-tracking/vectors.py
uv run --locked python -m unittest discover -s research/62-radar-tracking -p test_vectors.py
uv run --locked python "$script" synthetic development selection
uv run --locked python "$script" development selection --dense --arms lk rank smooth
```

Before confirmation, complete the [selection replay and report](README.md#reproduce) through `report.py selection`. The report creates the required private lock at `.radar-week/62/results/freeze.json`.

```sh
uv run --locked python "$script" confirmation --arms still lk rank guard
uv run --locked python "$script" confirmation --dense --arms lk rank guard
```
