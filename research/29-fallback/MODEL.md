# Choosing between older radar and a delayed coastal gauge

We compared four ways to mix a 15–35-minute-old radar scan with the local gauge backup at the same exact +15 target. Each radar forecast used a complete archived quartet ending at the specified scan age, interpolated to the target lead, followed by the frozen growth mapping. The backup requires a complete coastal hour ending 35 minutes before issue and uses a three-day frequency adjustment when available. Its coefficients and model choices were frozen using winters 2023–24. The clock is restricted to the ten-minute target grid supported by the gauge-model replay. Historical publication times are simulated.

Winter 2025 development deliberately withheld fresher radar. Four 14-day cross-validation blocks used a one-day exclusion on either side of each validation block. A shared convex blend and a single-source switch both tied the radar-only control at 0.009254 Brier. Separate weights by age and by radar probability were worse (0.009265 and 0.009276). Development selected radar alone. This produces exactly the same probabilities as the stale radar reference. Each age is evaluated separately to avoid counting five versions of the same target as independent. [Frozen choice and development scores](lock.json)

We then withheld fresher scans in January–March 2026. In a sensitivity check, we used the current three-winter local backup and required radar estimates at all five ages for every comparison. On 5,870 identical target minutes (17 wet on five dates), older radar had these paired Brier gains over the local backup:

| Scan age at issue | Gain over local gauge | 95% two-day interval |
|---|---:|---:|
| 15 min | +14.98% | −16.65% to +35.89% |
| 20 min | +10.40% | −32.44% to +32.89% |
| 25 min | +10.02% | −27.87% to +30.21% |
| 30 min | +11.29% | −8.94% to +23.84% |
| 35 min | +7.50% | −12.21% to +21.21% |

For the age-15 forecast on February 3 at 05:50, the gauge backup gave 0.69% and stale radar gave 51.83%; the target was wet. On February 27 at 02:30, radar gave 54.80% and the gauge model 0.82%; that target was dry. Neither the sample nor the cross-validation results establish a reliable switch for such cases. The sensitivity check changes both the gauge training and the radar coverage criterion relative to the main confirmation, so its differences cannot be attributed to either change alone.

On the larger per-age age-15 confirmation panel with the earlier gauge fit, radar beat the backup by 15.99% (−14.48% to +36.85%) over 6,223 targets. It lost 1.13% to the available fresh growth forecast. The age-35 panel gave an 8.48% improvement over the gauge (−10.93% to +22.25%) across 5,928 targets.

We also selected the newest available older quartet from the same five ages when the scheduled quartet was absent in the archive. In winter 2025 it recovered 555 of 667 such requests on the complete gauge clock; all four wet requests were among the 112 it could not recover. In January–March 2026 it recovered 410 of 1,701; all 1,701 verified dry. On the 410 recovered cases its Brier error was 0.0000122 vs 0.0000626 for the earlier-fit local gauge. These archive gaps provide no wet comparisons between the two sources. Keep gauge fallback coverage, retain the existing service, and record both candidates prospectively if a previous complete radar sequence actually arrived before the issue deadline. [Per-panel scores, paired intervals, fresh live/growth controls, coverage and error cases](scores.json)
