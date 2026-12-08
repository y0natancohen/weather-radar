# Where the previous challenger lost wet skill

Using complete minute-gauge observations within 15 minutes either side of each target, classify measured wet targets as starting (tips only afterward), ending (tips only beforehand), isolated (neither), or continuing (both). Classify nearby dry observations as before, after, or between recorded tips. A single gauge increment is the observable event. The onset of actual precipitation can differ. Group storms by the previous active challenger’s mean RPS on wet targets. Positive gain means lower RPS. The dry-neighbor figures use every supported active timestamp and serve as transition diagnostics.

| First scored wet time, local | Wet times | Start / continuing / end / isolated | Wet RPS gain | Dry times after rain | After-rain RPS gain |
|---|---:|---:|---:|---:|---:|
| 2026-04-01 17:10 | 6 | 2 / 2 / 1 / 1 | -0.002392 | 24 | -0.000055 |
| 2026-04-02 21:55 | 2 | 0 / 1 / 1 / 0 | -0.005222 | 4 | -0.000003 |
| 2026-04-08 09:25 | 3 | 0 / 3 / 0 / 0 | -0.003216 | 6 | -0.003227 |
| 2026-10-01 11:50 | 1 | 0 / 1 / 0 / 0 | -0.000802 | 2 | +0.000004 |
| 2026-11-08 06:50 | 1 | 0 / 0 / 0 / 1 | -0.000177 | 2 | +0.000001 |
| 2026-12-07 15:50 | 1 | 0 / 0 / 0 / 1 | -0.000672 | 2 | +0.000002 |
| 2026-12-07 23:05 | 11 | 1 / 7 / 3 / 0 | -0.001993 | 11 | +0.000390 |

Across the seven losing storms, three scored starts improved on average (+0.009631). The 14 continuing wet targets lost 0.005440 and the five ending targets lost 0.000265. Across the six winners, the 157 continuing targets improved 0.005099. Dry targets soon after a gauge tip got worse in both groups (51 and 196 targets, respectively).

The delayed gauge input covers an hour ending 35 minutes before the target. Among losing storms, the 14 wet targets with no previous observed gauge increment in that input lost 0.006138 RPS and had their mean probability of rain reduced 0.99 percentage points. The 11 wet targets with a positive gauge increment improved 0.002538. The six winning storms showed the same direction in both groups.

In a controlled replay, removing just the delayed-gauge adjustment while retaining the fitted radar contribution reduced wet RPS on the quiet-gauge subset by 0.008943 in the seven losing storms and 0.012661 in the six winning storms. The same change increased wet RPS on the positive-gauge subset by 0.001093 and 0.004177. This intervention isolates how the fitted adjustment behaves on verified wet targets. Its impact on dry targets must also be scored before changing the forecast.

[Per-event and phase measurements](diagnosis.json) · [Replay](diagnose.py)
