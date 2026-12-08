# Tel Aviv Coast storm motion, radar texture, and real input delays

## Two very different errors

At 15:35 on March 14, the +15 challenger gave a 53.6% rain probability. No echo remained within 3 km at verification, and the station recorded no rain for an hour either side. Both estimated motion components hit their speed limits. Halving the speed in the same four scans lowered the **raw** projected radar signal from 1.000 to 0.079. On January 28 the same intervention worsened a miss. The station pixel strengthened from zero to rank 12 between 13:30 and 13:40, when the gauge recorded 0.3 mm. These two cases motivated tests on earlier training and selection dates. The case dates remain diagnostic. [Case analysis and intervention](cases.md)

## Radar texture

Four feature families measured positive echo contrast, roughness, persistence and their combination on projected radar patches. The combined fit won the older-to-newer development comparison (960 fitting scans, 729 validation scans) and reduced Brier error by 2.80% there. After refitting on both training periods, it **increased Brier error by 2.44%** on the fixed 788-forecast selection panel compared with calibrated growth (95% interval for the increase 0.62%–4.22%). It gained 0.90% against calibrated live radar, with an interval spanning zero. Growth scored 0.010440 and texture scored 0.010694. Roughly 90% of the increase came from wet targets. Keep calibrated growth. [Feature coefficients and development scores](lock.json) · [Selection scores and errors](scores.json)

Repeating selection with the original older-period fit increased error by 2.36%, compared with 2.44% after refitting. Both fits lost to growth on ten dates and improved on three; other dates made no material contribution. Refitting alone cannot explain the failed transfer. [Controlled refit check](refit-check.json)

## Motion near its speed limit

We fit three forecast alternatives on earlier weather: 75% of the estimated speed, an equal blend at 75/100/125%, and an equal blend at 50/75/100%. Each could change the growth forecast only when a motion component hit the speed cap. Only 3 of 1,689 development cases met this condition, all dry. The fitted blend put zero weight on each adjustment. Selection had 22 capped cases, including three wet minutes. The fitted model exactly tied growth. Forcing the single 75%-speed setting changed 19 forecasts and increased overall selection error by 4.81%. This intervention warns against a blanket speed cut; the small development sample leaves smoother measures of tracking uncertainty open. [Motion lock](motion-lock.json) · [Scores](motion-scores.json)

## What if the rain gauge is late?

At nine actual requests from 23:13 to 02:13, the most recent station reading was about 18–30 minutes old. Four responses contained the whole hour ending 20 minutes before request. The archive replay assumes that hour is available. We applied each request's availability scenario to every forecast and averaged its squared errors. For delayed cases the strict policy used the existing missing-gauge behavior. An alternative used the latest contiguous history under the observed lag. The latter simulates contiguous history ending at the most recent minute. All scenarios share the same forecasts and observations, and the nine receipts come from one night.

| +15 Brier improvement over growth | Assume archive available | Drop missing gauge history | Use older history |
|---|---:|---:|---:|
| Fixed selection | +1.70% | +1.53% | +1.64% |
| Eight-week winter census | +2.67% | +2.51% | +2.66% |
| January transfer | +5.22% | +5.24% | +5.22% |
| March transfer | −1.83% | −1.81% | −1.83% |

Using the older readings recovered most of the lost winter skill in this simulation. It did not resolve the March loss. The historical weather and the observation-delay scenarios are unpaired in time. Collect receipts during actual rain before using this as an operational policy. [All horizons, scores, and paired intervals](latency.json)

## Prospective issue

At the 02:15 issue, the first three requested radar images were available but IMS returned HTTP 404 for the required 02:05 scan. A separate check also returned 404 just after the issue deadline. Record this as unavailable. Future prospective issues will retry transient radar failures within the forecast deadline and retain the attempt timestamps. Six offline tests exercise transient recovery, deadlines and immutable records. The 01:50 forecast still awaited verification in this round. [Original issue record](../16-forward/shadow/20261208T0015Z.json) · [Independent recheck](radar-recheck.json)


## Can an older scan keep the forecast available?

A previous forecast can be reused only if its target time matches exactly. A scan five minutes older filled 91 of 1,764 archive gaps at +10, about 5.2%. All 91 station minutes were dry. In a second test, we deliberately withheld fresh scans at 6,172 otherwise supported origins. The older forecast had 1.12% higher Brier error than fresh radar and 21.73% less than the frozen climatology. The test included ten wet minutes on three dates. The +5 results showed the same tradeoff. Longer outages and +15 requests require a different forecast path. Archive availability is only a proxy for live publication. [Exact-target fallback diagnostics](stale-scan.json)
