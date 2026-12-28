# Radar movement between forecast times

**The ranking depended on the echo cutoff.** With the original cutoffs, mask LK led on echo location from +5 through +25 and dense dual led from +35 through +55. Mask LK led the nine-lead average by 0.00102 FSS. With a common 0.50 cutoff, dense dual led by 0.01093 over mask LK. Dense dual had the lowest continuous pixel error. This short radar replay does not establish a new tracker champion.

## Nine intermediate leads

Higher FSS and CSI are better. Lower pixel error is better. Common FSS restricts all leads to 632 issues with complete radar verification. The central columns use the inner 16×16 square. Each number averages the nine pooled lead metrics.

| Tracker | Cutoff | FSS | Common FSS | Pixel error | Central CSI | Central precision | Central recall | Central area ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Combined | 0.50 | 0.74237 | 0.75560 | 0.04532 | 0.4239 | 0.5671 | 0.6095 | 1.075 |
| Mask LK | 0.50 | 0.75481 | 0.76604 | 0.06340 | 0.3980 | 0.5174 | 0.6171 | 1.193 |
| Rank LK | 0.50 | 0.74699 | 0.75703 | 0.06447 | 0.3883 | 0.5078 | 0.6044 | 1.190 |
| Persistence | 0.50 | 0.49786 | 0.50560 | 0.09901 | 0.2073 | 0.3259 | 0.3445 | 1.070 |
| Stationary | 0.50 | 0.72039 | 0.73665 | 0.04447 | 0.4016 | 0.5638 | 0.5654 | 0.996 |
| Mask warp | 0.50 | 0.74220 | 0.75530 | 0.04549 | 0.4218 | 0.5633 | 0.6102 | 1.081 |
| Rank warp | 0.50 | 0.74207 | 0.75516 | 0.04545 | 0.4217 | 0.5635 | 0.6098 | 1.080 |
| Frozen dual¹ | 0.34 | 0.74756 | 0.75323 | 0.04050 | 0.4338 | 0.4990 | 0.7544 | 1.518 |
| Dense dual | 0.34 | 0.75379 | 0.75934 | 0.04033 | 0.4372 | 0.5001 | 0.7636 | 1.534 |
| Frozen linear¹ | 0.34 | 0.73265 | 0.73921 | 0.04103 | 0.4233 | 0.4896 | 0.7425 | 1.520 |
| Dense linear | 0.34 | 0.73731 | 0.74341 | 0.04088 | 0.4255 | 0.4888 | 0.7526 | 1.549 |

¹ Frozen dual at Now uses the +15 code with the Now spatial projection. Frozen linear uses this same field as its first anchor. Both neural crossfades are exploratory.

## FSS by target time

| Tracker | Cutoff | +5 | +10 | +20 | +25 | +35 | +40 | +45 | +50 | +55 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Issues | — | 768 | 771 | 769 | 767 | 764 | 762 | 765 | 777 | 766 |
| Combined | 0.50 | 0.9109 | 0.8814 | 0.8234 | 0.7913 | 0.7025 | 0.6771 | 0.6545 | 0.6374 | 0.6027 |
| Mask LK | 0.50 | 0.9180 | 0.8869 | 0.8291 | 0.7996 | 0.7156 | 0.6923 | 0.6718 | 0.6548 | 0.6252 |
| Rank LK | 0.50 | 0.9175 | 0.8857 | 0.8265 | 0.7956 | 0.7064 | 0.6779 | 0.6544 | 0.6422 | 0.6165 |
| Persistence | 0.50 | 0.7695 | 0.6962 | 0.5649 | 0.5135 | 0.4314 | 0.3991 | 0.3784 | 0.3712 | 0.3566 |
| Stationary | 0.50 | 0.8962 | 0.8752 | 0.8119 | 0.7899 | 0.6801 | 0.6303 | 0.5979 | 0.6050 | 0.5971 |
| Mask warp | 0.50 | 0.9123 | 0.8815 | 0.8234 | 0.7911 | 0.7022 | 0.6766 | 0.6539 | 0.6365 | 0.6023 |
| Rank warp | 0.50 | 0.9124 | 0.8815 | 0.8234 | 0.7912 | 0.7021 | 0.6764 | 0.6533 | 0.6362 | 0.6021 |
| Frozen dual¹ | 0.34 | 0.8743 | 0.8530 | 0.8108 | 0.7875 | 0.7137 | 0.6914 | 0.6737 | 0.6690 | 0.6546 |
| Dense dual | 0.34 | 0.8931 | 0.8601 | 0.8131 | 0.7887 | 0.7192 | 0.6952 | 0.6785 | 0.6739 | 0.6624 |
| Frozen linear¹ | 0.34 | 0.8619 | 0.8383 | 0.8049 | 0.7808 | 0.7110 | 0.6791 | 0.6450 | 0.6380 | 0.6349 |
| Dense linear | 0.34 | 0.8834 | 0.8448 | 0.8063 | 0.7780 | 0.7131 | 0.6806 | 0.6465 | 0.6401 | 0.6432 |

### Original lead checks

The combined, rank LK, persistence and frozen dual FSS, central CSI and weighted rank ≥9 CSI reproduce the Phase 63 reference at all three leads to absolute tolerance 10⁻¹². These leads have zero weight in the nine-lead mean.

| Tracker | Cutoff | +15 | +30 | +60 |
| --- | ---: | ---: | ---: | ---: |
| Issues | — | 777 | 762 | 769 |
| Combined | 0.50 | 0.8504 | 0.7478 | 0.5606 |
| Mask LK | 0.50 | 0.8552 | 0.7583 | 0.5880 |
| Rank LK | 0.50 | 0.8533 | 0.7511 | 0.5813 |
| Persistence | 0.50 | 0.6253 | 0.4714 | 0.3393 |
| Stationary | 0.50 | 0.8504 | 0.7478 | 0.5606 |
| Mask warp | 0.50 | 0.8504 | 0.7478 | 0.5606 |
| Rank warp | 0.50 | 0.8504 | 0.7478 | 0.5606 |
| Frozen dual¹ | 0.34 | 0.8315 | 0.7574 | 0.6225 |
| Dense dual | 0.34 | 0.8383 | 0.7576 | 0.6356 |
| Frozen linear¹ | 0.34 | 0.8315 | 0.7574 | 0.6225 |
| Dense linear | 0.34 | 0.8383 | 0.7576 | 0.6356 |

## Paired checks

Projecting to each target improved FSS over stationary interpolation of neural outputs at every missing lead for both networks. At +45, the midpoint of the longest gap, dense dual scored 0.6785 against 0.6465 for its crossfade. Mask warp scored 0.6539 against 0.5979 for stationary combined interpolation and 0.6545 for direct combined transport.

The table shows exploratory changes in nine-lead mean FSS. A positive number favors the first method. The final column is the lowest difference after removing any one group. In each comparison, 98.72% of bootstrap draws had defined scores. Treat the intervals cautiously because there are only three supported radar storms.

| Difference | Mean | Conditional 95% interval | Lowest after omission |
|---|---:|---:|---:|
| Mask LK minus combined | +0.01244 | -0.00436 to +0.03544 | -0.00155 |
| Dense dual minus combined | +0.01142 | +0.01027 to +0.03413 | +0.01030 |
| Dense dual minus frozen dual | +0.00623 | +0.00167 to +0.00748 | +0.00343 |
| Frozen dual minus frozen linear | +0.01491 | +0.01328 to +0.03382 | +0.01491 |
| Dense dual minus dense linear | +0.01648 | +0.01498 to +0.03862 | +0.01618 |
| Mask warp minus stationary | +0.02181 | -0.01246 to +0.02551 | -0.00972 |
| Rank warp minus stationary | +0.02168 | -0.01168 to +0.02392 | -0.00894 |

## Common-cutoff sensitivity

This exploratory check changes only the neural cutoff from 0.34 to 0.50. The continuous pixel errors stayed identical. The higher cutoff reduced the dense model’s central predicted area ratio from 1.534 to 1.099. Precision rose from 0.500 to 0.595 while recall fell from 0.764 to 0.657. The gain over combined rose to 0.02337 FSS, but its conditional 95% interval spans −0.06593 to +0.02766. A preferred operating point cannot be established from these three storms.

| Tracker at 0.50 | Mean FSS | Common FSS | Central CSI | Central precision | Central recall | Central area ratio |
|---|---:|---:|---:|---:|---:|---:|
| Combined | 0.74237 | 0.75560 | 0.4239 | 0.5671 | 0.6095 | 1.075 |
| Mask LK | 0.75481 | 0.76604 | 0.3980 | 0.5174 | 0.6171 | 1.193 |
| Frozen dual¹ | 0.76185 | 0.77540 | 0.4523 | 0.5990 | 0.6406 | 1.064 |
| Dense dual | 0.76574 | 0.77846 | 0.4570 | 0.5948 | 0.6566 | 1.099 |
| Frozen linear¹ | 0.73189 | 0.74856 | 0.4250 | 0.5905 | 0.5932 | 0.994 |
| Dense linear | 0.74399 | 0.75988 | 0.4360 | 0.5878 | 0.6187 | 1.046 |

The +5, +10 and +55 leads favored mask LK at the common cutoff. Frozen dual led +25 and dense dual led the other five intermediate leads.

## What this measures

The [tracker registry](../62-radar-tracking/tracker_champion.json) selects combined. This retrospective check uses its [spatial score](../62-radar-tracking/TRACKING.md) to measure where echoes went. Surface rain probabilities have a different target and a separate evaluation.

The [December 10–17 ledger](../63-learned-radar/receipts.json) has 1,825 radar scans. At 801 issues all four input scans had arrived by issue time. The last scan predates issue time by ten minutes. The forecast uses only that quartet. Each lead uses the same verifying images for all methods. An absent scan drops only the affected forecast pair. The nine intermediate leads get equal weight. The nine leads contribute 6,909 verified issue and target pairs. Of the 801 issues, 632 have all nine images. The common-issue sensitivity uses those 632 issues only. The issue sequence matches Phase 72 exactly.

An echo has observed rank at least 1. Transport and warped forecasts use **0.50** coverage. Both neural models and their crossfades use the **0.34** cutoff selected for the frozen model in Phase 63. Different cutoffs affect echo extent. The continuous mean squared error uses unthresholded coverage and the same binary target. Lower error is better. Coverage need not be a calibrated rain probability.

The fractions skill score (FSS) compares forecast and observed echo fractions in 9×9 neighborhoods. Pool the squared differences and squared fraction totals separately in the central 16×16 square and the disjoint remainder of the 66×66 region. Subtract each error ratio from 1 and combine with weights 0.6 and 0.4. Higher FSS indicates closer spatial agreement. Central critical success index (CSI) counts hits divided by all pixels with a predicted or observed echo. An area ratio of 1 means predicted and observed echo pixel counts match, regardless of location.

The [Phase 62 grouping](../62-radar-tracking/splits.py) separates storms only after six continuously observed hours of clear scans. Use the latest input time to assign each issue to its radar storm or local quiet day. Keep storms at the edges to reproduce the original receipt schedule. There are three radar storm groups and three quiet-day groups. The largest contributes 455 of 801 issues. All three storms have echoes in both zones at all nine leads. This is short of the ten storms required for a registered challenge. For each paired comparison resample these six groups 5,000 times with seed 62 and pool the underlying counts again in each draw. Report conditional 95% intervals over draws with defined scores.

## Forecasts

- **Combined** transports the echo mask with Lucas–Kanade (LK), smooths it and adds a decaying growth residual. **Mask LK** omits the smoothing and residual. **Rank LK** estimates motion from radar intensity. **Persistence** holds the last scan fixed.
- **Stationary** blends the two adjacent combined forecasts at the same pixel. **Mask warp** and **rank warp** move each forecast to the intermediate time using the indicated flow before blending. Both forecasts come from the same issue. At least one sampling location lies outside the 82×82 forecast for 5.46% of domain cells with mask warp and 5.50% with rank warp, averaged over all 801 issues and nine intermediate leads. Use the nearest edge for those locations. See [field construction](FIELDS.md).
- **Frozen dual** reprojects all inputs to each requested time. It interpolates the three lead indicators. Now, +5 and +10 all use the +15 code. **Dense dual** learns 13 separate lead indicators with the same network architecture on 2025 radar only.
- **Frozen linear** and **dense linear** are exploratory. They blend neural coverage between the four predicted fields at 0, 15, 30 and 60 minutes without moving pixels. Frozen linear uses the +15 code for its Now field.

## Reproduce

Use the same private Phase 62 radar directory as [fields73.py](fields73.py). Rebuild the dense fit using the [training instructions](DUAL.md) before inference. The feature bank and per-issue scores stay in the ignored output directory. Only aggregate scores appear in [echo.json](echo.json).

```sh
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
R=research/73-motion
uv run --locked python -m unittest discover -s "$R" -p test_echo73.py
uv run --locked python "$R/echo73.py" extract "$RADAR62/recent.gz"
uv run --locked python "$R/echo73.py" infer
uv run --locked python "$R/echo73.py" report
```
