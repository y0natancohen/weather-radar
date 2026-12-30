# Radar-conditioned station intensity

[One Coast dataset](../coast-history/SPLITS.md) supplies all matched rows. **Benchmark** identifies the 561 issues used for model selection. **Cutoff fit** identifies the 656 issues used for fitting rain decisions. Scores on those rows are diagnostic.

**Advance the +15-only adjustment on top of the 50/50 station blend for review. Keep serving v7 pending approval.** This exploratory candidate had the lowest benchmark RPS. It improved on the fixed blend by 0.18% on benchmark rows and 0.16% on cutoff fit rows. V7 still had lower error during actual downpours and brief bursts.

[Protocol](PLAN.md) · [All scores and fits](results.json) · [Fixed blend](../76-station-calibration/README.md) · [Benchmark](../coast-benchmark/DECISIONS.md)

## Matched comparison

The v3-peak3 benchmark scores the highest three-minute mean rate in each complete centered five-minute window. Each issue contributes equally to normalized five-class RPS at Now, +15, +30 and +60. Lower wins. All 18 configurations used 561 benchmark issues and the same 656 cutoff fit issues. The benchmark score alone qualifies a forecast for review. The cutoff fit replay is a separate retrospective check.

| Station intensity | Benchmark RPS | Cutoff fit RPS | Benchmark change vs v7 | Cutoff fit change vs v7 |
|---|---:|---:|---:|---:|
| V7 | 0.06534854 | 0.02364068 | — | — |
| Fixed 50/50 | 0.06506986 | 0.02258997 | −0.43% | −4.44% |
| 50/50 with projected rank at all future leads | 0.06506620 | 0.02282571 | −0.43% | −3.45% |
| 50/50 with current rank | 0.06510610 | 0.02268289 | −0.37% | −4.05% |
| 50/50 with both ranks | 0.06510164 | 0.02290146 | −0.38% | −3.13% |
| 50/50 with projected rank at 100%, 50%, 25% | 0.06497989 | 0.02263845 | −0.56% | −4.24% |
| **50/50 with projected rank at +15 only** | **0.06495160** | **0.02255476** | **−0.61%** | **−4.59%** |

We first tested projected rank across all future leads. Its gain over the fixed blend was 0.006% benchmark, and error rose 1.04% cutoff fit. +15 improved on both sets. Both farther leads worsened. We then tested two exploratory schedules on these same observations. One halves the adjustment each time the lead doubles. The other applies it only at +15. Neither result is an independent confirmation. The probability of rain, Now forecast, regional expert and station weight stay fixed. The observed rain, onset and cessation decision metrics therefore match v7.

| Lead | Fixed benchmark | Projected benchmark | Fixed cutoff fit | Projected cutoff fit |
|---|---:|---:|---:|---:|
| Now | .056658 | .056658 | .017217 | .017217 |
| +15 | .055183 | .054710 | .021033 | .020892 |
| +30 | .067508 | .067702 | .025206 | .025571 |
| +60 | .080931 | .081195 | .026904 | .027623 |

The other controls used v7 shares or the full complete-window correction with total or direct rate labels. None of these radar variants beat benchmark v7. Full corrections did best cutoff fit, including the fixed total fit at 0.02191257. The results file names v7 `total_center`, the fixed blend `half` and the +15-only variant `half_near`.

## Did it capture short bursts?

For future targets only, we isolated windows with at least one dry minute and one or two minutes at Heavy intensity or higher (≥1/6 mm/min). This diagnostic keeps the same peak-three RPS. Heavy minutes can be separated. Each count refers to a forecast window, and several forecasts can verify against the same event.

| Observations | Benchmark | Cutoff fit | +15-only vs v7 benchmark | +15-only vs v7 cutoff fit |
|---|---:|---:|---:|---:|
| Dry | 1,247 | 1,800 | −12.68% | −11.47% |
| Rain with a dry center | 230 | 87 | −3.48% | −8.20% |
| Rain with a wet center | 206 | 81 | +6.52% | +2.71% |
| Heavy or Violent by peak-three rate | 113 | 25 | +8.11% | +5.11% |
| Brief heavy minutes with a dry break | 50 | 19 | +6.40% | +7.05% |

The last two rows overlap other groups. Only 18 of 50 and 7 of 19 brief bursts reached Heavy+ by the benchmark definition. Every Heavy+ window had at least three wet minutes. A minute at 0.2 mm surrounded by zeroes has a three-minute mean of 0.0667 mm/min, which is Moderate. A one-minute burst of 0.5 mm would reach Heavy. The data do not establish performance on that extreme case.

The +15 adjustment reduced Heavy+ window error relative to the fixed blend by 0.79% on benchmark rows and 1.67% on cutoff fit rows. Across all weather its Heavy+ Brier was 0.053603 and 0.011743, better than v7's 0.054009 and 0.013240. These aggregate gains coexist with worse performance during actual heavy rain. Mean future Moderate+ probability moved from 17.69% to 15.07% against 14.97% observed benchmark. Cutoff fit it moved from 9.01% to 7.66% against 4.12% observed.

## Fit and uncertainty

Use the Phase 76 historical calendars, training weights and complete wet labels. Join [Phase 58 projections](../58-future/README.md) by issue minute. One otherwise eligible +60 training example lacked a radar projection. The slope fit used 519, 494 and 469 wet windows. The benchmark baseline shares retain all Phase 76 training rows. The first 12 radar columns match the matched panel after undoing the square root transform on 244 shared issues within 0.0000005. No evaluation outcome enters fitting.

Center square-root echo rank at its training mean for each lead. Fit one shared nonnegative slope per signal by weighted conditional log likelihood against the complete-window wet distribution. For wet class index k from 0 to 3, multiply its prior by exp(k × slope × centered rank), then normalize. For both signals sum the two contributions in the exponent. The projected total slope is 0.21515. At +15 the center is 1.62317. We transfer the same total slope to v7, the midpoint and the corrected total prior. Translate the total forecasts with the fixed training-only map. The direct rate arm replaces only the translated station component. One unified distribution goes to the judge.

Paired 95% intervals resample entire groups 10,000 times. The +15-only minus fixed difference was −0.000118 [−0.000277, −0.000040] benchmark and −0.000035 [−0.000091, +0.000031] cutoff fit. Removing one cutoff fit storm reversed the comparison with the fixed blend. Against v7, the benchmark interval [−0.000608, +0.000146] spans zero. All single storm omissions favored +15-only over v7 for both roles. There were four benchmark groups and three cutoff fit groups with rainy future targets. The intervals exclude selection uncertainty.

The review pipeline returned `pending_approval`. This replay covers matched Coast anchors only. Before activation, verify the +15 rank from issue-time serving inputs and reproduce the candidate in the complete predictor, including interpolation and missing-station behavior. Keep the single RPS rule. Retain burst diagnostics and test the locked rule separately on other storms.

## Reproduce

Use Python 3.12 and the private matched Coast panel. Keep issue-level outputs outside Git. Repeated runs must reproduce the same files.

```sh
uv run --locked python research/coast-benchmark/freeze_rate.py "$PANEL"
r=research/77-radar-intensity
uv run --locked python "$r/replay_radar.py" "$PANEL" .radar-week/full77
cmp "$r/results.json" .radar-week/full77/results.json
uv run --locked python -m unittest discover -s "$r"
```
