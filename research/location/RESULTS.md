# Location-aware results, December 17

**The best exploratory blend reduced future Brier by 2.73% at Coast. Keep the current release.** The gain at +15 was effectively a tie. The replay cannot establish an all-metrics win or a citywide improvement. No configuration, benchmark or release threshold changed.

## Paired Coast comparison

All rows use the same 561 issues and complete centered five-minute labels per lead. Lower Brier and five-class ranked probability score (RPS) are better. Future scores weight the three leads equally. RPS averages the squared cumulative errors across the four class boundaries.

| Forecast | Now | +15 | +30 | +60 | Future Brier | Future RPS |
|---|---:|---:|---:|---:|---:|---:|
| Current regional | .106228 | .159027 | .197451 | .222173 | .192884 | .119696 |
| Phase 43 | — | .097292 | .125842 | .169917 | .131017 | .107778 |
| Current at Coast | .106228 | .091757 | .117306 | .152167 | .120410 | .091420 |
| Point and source stack | .09595 | .09865 | .12305 | .17467 | .13212 | .09564 |
| Trajectory predictor | .087125 | .092456 | .113886 | .147737 | .118027 | .089149 |
| Trajectory with 20% forest | .087041 | .092632 | .113542 | .147024 | .117733 | .089185 |
| Trajectory with 25% Coast correction | .087125 | .091647 | .113319 | .146464 | .117143 | **.088752** |
| 10% forest then 25% Coast correction | **.087006** | .091746 | **.113248** | **.146382** | **.117125** | .088803 |

The current Coast row uses smoothed Now and motion-corrected future probabilities with regional intensity shares. The frozen scorer also reports an older .121991 Phase 51 baseline. The gains above compare against .120410. See [the replay outputs](results.json) for all variants, counts, fitted research cutoffs, source effects at seven points and CSV hashes. See [the method and commands](README.md) to rerun.

The trajectory predictor implements the complete GPS API. It uses all sources at every point and needs no station-specific forecast. It improves Now by 17.98% and future Brier by 1.98% at Coast. Using regional wet-class fractions instead of the fitted local intensity classifier raised future RPS from .089149 to .09188 at fixed wet probability. We tested the combinations at seven points across all 561 issues. The strongest combination also passed a 21-issue [full-grid replay](RADAR.md#joint-replay) through the predictor. It lacks matching release calibration.

The best blend uses the trajectory model and 10% random forest, followed at future leads by 25% of the Coast residual with a ten-pixel distance scale. At Coast the distance weight is always one, so this benchmark cannot select that scale. Relative improvements are 18.09% Now, 0.01% at +15, 3.46% at +30 and 3.80% at +60. Dropping the forest costs .000018 future Brier, helps RPS and simplifies replay. Carry both into comparison.

## What the averages hide

Negative differences favor the best blend. The 95% date bootstrap for future Brier spans −.00655 to +.00044. Now spans −.03223 to −.00292. The small panel and repeated selection make the results retrospective. Onset means dry Now and wet at target. Cessation means wet Now and dry at target.

| Horizon | Brier difference | Onset | Continuing rain | Cessation | Both dry |
|---|---:|---:|---:|---:|---:|
| +15 | −.00001 | −.00080 | +.00048 | −.00519 | +.00081 |
| +30 | −.00406 | +.00960 | −.00399 | +.00593 | −.00930 |
| +60 | −.00579 | −.02422 | −.05736 | +.01703 | +.00334 |

Wet Now improved in all four storms, while dry Now lost .01868. At +60, wet-window changes in chronological storm order were +.04360, +.01036, −.05300 and −.11229. The +30 wet score worsened in three storms. No other gauge supplied complete dry examples.

## Decisions

These are binary windows on the same 561 issues. The current release uses published cutoffs. The trajectory thresholds maximize F1 on earlier chronological training-fold forecasts. Training-fold prevalence was 3.13% across leads compared with 25.76% here. Different calibration sets limit comparisons.

| Lead | Trajectory cutoff | Precision, current → trajectory | Recall | F1 | False alarms | Misses |
|---|---:|---:|---:|---:|---:|---:|
| Now | .67852 | .713 → .871 | .789 → .521 | .749 → .652 | 45 → 11 | 30 → 68 |
| +15 | .85288 | .816 → .914 | .613 → .387 | .700 → .544 | 19 → 5 | 53 → 84 |
| +30 | .66593 | .642 → .793 | .689 → .466 | .664 → .587 | 57 → 18 | 46 → 79 |
| +60 | .73044 | .527 → .766 | .523 → .238 | .525 → .364 | 71 → 11 | 72 → 115 |

The blend needs its own thresholds. A diagnostic swept all possible cutoffs without exporting a threshold. With strictly fewer false alarms, its minimum possible misses were 30, 61, 37 and 59. Even with hindsight the blend cannot reduce both counts at Now or +15. Improve ranking there. A cutoff change alone cannot do it. Probability calibration error in ten equal-width bins, fitted cutoffs for the other experts and counts are in the JSON.

## Which sources matter

These are paired changes to the trajectory predictor. Each removal occurs before feature construction or explicitly masks the source group. The fixed model neutralizes a fully absent group at its training mean. Every normal packet has all five station histories, METAR and GFS. These interventions measure sensitivity outside the normal coverage.

| Inputs | Now Brier | Future Brier |
|---|---:|---:|
| Complete | .087125 | .118027 |
| Remove airport | .098184 | .131824 |
| Remove numerical forecast | .087772 | .118193 |
| Remove Coast at inference | .087014 | .117855 |
| Remove Coast during fitting and inference | .087162 | .117828 |
| Remove all gauges at inference | .087335 | .117972 |
| Remove all gauges during fitting and inference | .087304 | .117931 |
| Delay stations by 25 minutes | .087104 | .117691 |

Airport observations made the largest difference. GFS helped slightly. Neither the newest gauge data nor the Coast history consistently helped here. Removing Kfar, Bet Dagan, Hadera or Ashdod individually changed future Brier by less than .00001. This measures their incremental value in this recipe. It cannot establish general source quality.

Coast is the only training label site, so withholding its inputs still uses its historical labels. Bet Dagan allows a genuine site exclusion. Using its 46 complete future rows, the regional score was .7265, trajectory .1762, Bet Dagan excluded from fitting and inference .1782, all gauges removed at inference .1815 and the best Coast blend .1870. **Every eligible Bet Dagan window was wet.** The 60 rows including Now reuse 24 distinct targets. Kfar has no qualifying one-minute series. See [the inventory](TRUTH.md). Accuracy and calibration remain unknown elsewhere.

## Release boundary

The local December 12–17 export has 1,236 issued Coast records. Only 569 had the exact four scans received by issue time. It contains derived station features or references and lacks the native histories and both GFS low-cloud fields needed here. The archive cannot replay these models faithfully. Preserve the receipt times and revisions when reconstructing inputs. Never treat absent observations as dry or substitute a published cutoff from another model. Use the [research priorities](../../RESEARCH_TODO.md) before any promotion review.
