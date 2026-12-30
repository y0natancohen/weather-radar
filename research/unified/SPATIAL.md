# Transfer to Bet Dagan

## Plan

1. Read the cached IMS Bet Dagan explicit minute packets for November 23 through December 6, using station 212 and the fixed winter clock from research/44-spatial/sites.py. Skip any target missing one or more of the five measurements centered at that target. Do not reconcile gaps with longer totals.
2. Restrict all forecasts to matching eligible issue and lead keys on the registered v2-centered Coast calendar. Verify input digests. Compute the regional forecast at the Bet Dagan radar pixel using the original four radar frames and production projection. Check the corresponding Coast projection against the snapshot. Keep local conditional wet intensities fixed.
3. Compare local regional and direct Coast wet forecasts with three blends. Assign 25%, 50% or exp(−distance in km / 10) of the forecast to Coast. Use great-circle distance. These fixed alternatives test partial transfer without fitting a station-specific radius.
4. Report coverage, rain counts, paired Brier and normalized five-class ranked probability score per lead and overall. Report wet and dry Brier separately when observed. Never treat unavailable labels as dry. Avoid fitting thresholds on these outcomes.
5. This test samples a Coast calendar and Bet Dagan observations may enter delayed expert inputs. Treat the scores as a spatial sensitivity check. They cannot establish performance at unseen stations or across Tel Aviv.

## Reproduce

Set DATA to the verified v2-centered directory and GAUGES to the existing spatial-gauges cache. No network access is needed.

```sh
uv run --locked python -m unittest discover -s research/unified -p test_spatial.py
uv run --locked python research/unified/spatial.py "$DATA" "$GAUGES" > /tmp/spatial.json
cmp /tmp/spatial.json research/unified/spatial.json
```

## Findings

Bet Dagan lies 7.66 km from Coast. Only 46 of 1,683 forecast and lead pairs had complete labels. These came from 45 issues over four dates and covered just 22 distinct targets. All measured labels were moderate or heavy rain. No dry cases or light showers qualified. [Full results and input digests](spatial.json)

| Forecast | +15 Brier (13) | +30 Brier (18) | +60 Brier (15) | Equal-lead Brier | Equal-lead RPS |
|---|---:|---:|---:|---:|---:|
| Local radar | .570705 | .728993 | .879777 | .726492 | .734536 |
| 25% Coast | .475395 | .635266 | .764099 | .624920 | .659393 |
| Distance (46.49% Coast) | .408504 | .563590 | .675372 | .549155 | .601624 |
| 50% Coast | .398903 | .552668 | .661825 | .537798 | .592792 |
| Coast | .302371 | .420858 | .497490 | .406906 | .485214 |

Coast had lower error on the observed wet windows. An always-wet forecast would have scored zero Brier on this subset. We cannot estimate false alarms, precision in ordinary weather, calibration across all conditions or the optimal transfer radius from these readings. Repeated leads share outcomes and the sparse packets cannot identify independent storms reliably. Keep this diagnostic out of champion selection. A useful follow-up requires explicit dry and wet ground truth away from Coast, with the verifying station excluded from model inputs.
