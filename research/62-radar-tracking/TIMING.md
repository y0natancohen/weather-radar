# When does an echo arrive or clear?

At each of the nine public points, use the observed state at the last scan S. A clear point can register an arrival. A point with an echo can register a clearance. Use the first pair of consecutive future scans in the opposite state. Date that transition to the first scan in the pair. Forecast coverage of at least 0.5 and observed rank of at least 1 denote echo.

Repeat this check through S+25, S+40 and S+70 minutes. With a ten-minute scan delay these align to issue +15, +30 and +60. A pair can first start at S+5 and last start five minutes before the cutoff. The interval includes the scan delay. These are echo transitions measured from S, so some precede the nominal issue time.

- Require the entire sequence through each cutoff. If any scan is missing, exclude the issue at that cutoff for every method. The report counts these exclusions separately.
- Count isolated one-scan reversals before the first sustained transition as false starts. Count paths with no confirmed change as right-censored. A final single reversal is pending and belongs to this censored group.
- Pair the first confirmed forecast and observation at each point. A positive signed error means the forecast was late. Mean signed and absolute error use only matches. Report misses, false predictions and neither separately. A miss or false prediction means only one path had a confirmed change by the cutoff.
- Divide matches within five minutes by the number of paths with either a forecast or an observed change. The denominator counts off-time matches once. This diagnostic penalizes unmatched transitions and remains undefined when neither side changes.

Overlapping paths and neighboring points share weather. Counts describe point paths and cannot establish the number of independent storms. Persistence predicts no changes by construction.

## Held-out timing

The [radar selection](freeze.json) retained combined at +15 and +30, and chose spread at +60. Each row projects one method over the entire sequence. The table includes combined at +60 for comparison. Complete trajectories numbered 2,395, 2,306 and 2,137 origins respectively.

| Issue lead | Method | Change | Matches | Misses | False | Bias (min) | MAE (min) | Within 5 min / union |
|---|---|---|---:|---:|---:|---:|---:|---:|
| +15 | Combined | Arrival | 64 | 113 | 67 | +1.02 | 2.11 | 25.4% |
| +15 | Combined | Clearance | 235 | 6 | 13 | −1.06 | 2.30 | 81.1% |
| +30 | Combined | Arrival | 100 | 194 | 100 | −0.25 | 4.05 | 21.1% |
| +30 | Combined | Clearance | 259 | 0 | 1 | −1.43 | 3.17 | 82.7% |
| +60 | Combined | Arrival | 182 | 328 | 225 | +0.77 | 6.76 | 15.8% |
| +60 | Spread | Arrival | 148 | 362 | 170 | −2.77 | 6.55 | 15.3% |
| +60 | Combined | Clearance | 259 | 0 | 0 | −1.53 | 3.26 | 82.6% |
| +60 | Spread | Clearance | 259 | 0 | 0 | −0.93 | 3.32 | 82.2% |

At +60, spread avoided 55 false arrivals and missed 34 additional observed arrivals. Comparing MAE on each arm's matches gives spread a 0.21-minute advantage. Holding the 123 shared arrival matches fixed reverses that result. Combined averaged 5.77 minutes of absolute error and spread averaged 5.93. On the 873 common selection matches the same comparison was 7.79 and 7.81 minutes. On 4,411 common development matches the errors were 8.39 and 8.47 minutes. The evidence does not establish a timing improvement.

At the longest cutoff the observations contained 1,329 isolated arrival spikes across 1,055 point paths. Among 18,464 right-censored arrival paths, 122 changed only at the end without confirmation. The two-scan definition excludes brief echoes. This test cannot judge surface rainfall.

[All methods and counts](timing.json) include matched and unmatched cases, complete origins, censoring and common matches. Follow the [replay and report steps](README.md#reproduce) through `report.py confirmation`. Run `uv run --locked python research/62-radar-tracking/timing.py development selection confirmation` to write `.radar-week/62/results/timing.json`.
