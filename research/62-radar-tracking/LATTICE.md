# Replaying the phase 44 nine-point radar check

Use the [phase 44 calendar](../44-spatial/compare.py) and its [feature definition](../44-spatial/fields.py). The historical advection arm used the second feature, `live`, which smooths a transported binary mask with a two-pixel Gaussian standard deviation. It thresholds the result at 0.5. Phase 62's `lk` thresholds unsmoothed coverage at the same value. To isolate smoothing, apply that Gaussian to the new LK field before thresholding, holding the flow and verifying pixels fixed.

Start the scan schedule 70 minutes before local midnight at the start of the target calendar. Advance by 15 minutes. Require four consecutive scans through S and the target at S + 10 minutes + lead inside the calendar. No intervening future scans are required. Use the nine original pixels and the phase 32 deduplicated archive decoded for this experiment. An echo is an observed nonzero pixel. Only the historical grid scores enter the comparison.

The main phase 62 scores use five-minute origins and purge cross-boundary radar events. They include additional dates and a different primary spatial domain. This replay checks historical scoring on the reconstructed calendar. The saved historical scores supply contingency counts by point and lead, without a list of accepted timestamps. Equality of counts cannot establish exact timestamp or byte identity.

## Results

| Target calendar | Lead | Point-times | Repeat CSI | Historical advection CSI | Phase 62 raw LK CSI | Disagreements with historical, raw / smoothed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| February 2026 | +15 | 18,603 | .2228 | .5068 | .4906 | 55 / 0 |
| February 2026 | +30 | 18,486 | .1216 | .3970 | .3785 | 55 / 0 |
| February 2026 | +60 | 18,279 | .0843 | .2694 | .2370 | 66 / 0 |
| Nov 23–Dec 6, 2026 | +15 | 10,431 | .1995 | .4383 | .4054 | 204 / 0 |
| Nov 23–Dec 6, 2026 | +30 | 10,395 | .1709 | .3542 | .3222 | 294 / 0 |
| Nov 23–Dec 6, 2026 | +60 | 10,377 | .1964 | .1765 | .1827 | 233 / 0 |

All 108 historical point-by-lead contingency tables matched on sample size, hits, false alarms and misses. The new raw LK decisions differed from the reconstructed historical advection on 907 of 86,571 point-times. Applying only the original smoothing removed every disagreement. Smoothing improved CSI at five of six calendar and lead combinations. On the later +60 calendar both advection variants lost to persistence.

The November 23–December 6 calendar overlaps the phase 62 confirmation period and runs beyond its end. This reproduction only checks method and calendar consistency. It provides no new independent test. PySTEPS issued singular-matrix warnings during outlier detection in both runs. All eligible origins remained in the calculation.

After freezing the phase 62 comparison, run the following commands from the worktree root. The script writes the paired totals, differing points, and reconstructed scan-minute digests under `.radar-week/62/lattice/`.

```sh
uv run --locked python research/62-radar-tracking/lattice_check.py selection
uv run --locked python research/62-radar-tracking/lattice_check.py confirmation
```
