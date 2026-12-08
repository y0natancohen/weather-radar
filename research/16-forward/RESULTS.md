# January and March coastal rain forecasts

**Decision at 01:52 Jerusalem time on December 8.** Retain calibrated growth as the +15 research champion. Both challengers lowered pooled Brier error, but the direction changed across periods. There were ten wet targets on three dates. The protocol required at least five wet dates, improvements against both references in both periods, and positive pooled lower bounds. [Locked protocol](../15-census/forward-protocol.md)

## Forecast results

The target was measurable rain in the one minute ending at the stated forecast time at Tel Aviv Coast. Hour and date boundaries use local time. Each simulated issue used a ten-minute-old scan and a twenty-minute gauge delay. Dates were January 19–31 and March 1–15, 2026. All eligible five-minute origins entered the evaluation. Relative gains below are percentage reductions in paired Brier error. The intervals resample two-day blocks within periods.

| Challenger | January vs growth | March vs growth | Pooled vs growth (95% interval) | Pooled vs calibrated live radar | Paired / eligible |
|---|---:|---:|---:|---:|---:|
| +5 radar trend and delayed gauge | +7.33% | −12.64% | +4.60% (−11.19 to +16.34%) | +5.99% | 6,265 / 8,030 |
| +15 weather-block shrinkage | +5.22% | −1.83% | +4.26% (−2.33 to +7.21%) | +3.27% | 6,263 / 8,026 |

The paired +15 Brier scores were 0.001317 for the challenger and 0.001375 for growth. With an identical climatology fallback wherever radar was unavailable, pooled gains over growth were +4.41% at +5 and +4.09% at +15. Only one wet March target landed on the clock. The earlier phase-07 study used 27 of these 28 weather dates on another sampling design, including the same +15 target offset. These results measure chronological transfer from training with partial reuse of evaluation weather. [Scores, calibration, and error traces](results.json)

## Errors and measurement

- On March 14 at 15:35 the +15 challenger assigned 53.6% probability. The station measured zero for all eleven minutes centered on the target. Across the 20 highest-probability dry targets, six had rain within five minutes on either side.
- On January 28 at 13:40 it assigned 2.1%, while the station measured 0.3 mm in that minute and 0.3 mm in the preceding minute. All ten wet targets had another wet reading within five minutes. Removing January 29 flipped the sign of the pooled +5 gain. The +15 gain stayed positive when any one date was removed.
- The station reported every minute inside both periods. Before enforcing issue or forecast boundaries there were four wet dates across all clock phases. Only three made it into the forecast sample. Independent ten-minute totals matched 4,029 comparable sums of minute readings. Radar supported 92.5% of January origins and 65.5% in March. Three sampled unsupported March 3 images were entirely transparent. The acquisition excluded these as unavailable. [Gauge clock](gauge-clock.json) · [Radar manifest](manifest.json)
- In a historical winter window survey, 36 of 99 overlapping 14-day windows contained five or more wet dates on a five-minute clock. All 71 six-week windows met that threshold. This describes one season before radar filtering. [Window study](window-design.json)

## Forecast and inference trials

Four earlier-winter blending policies tested whether calibrated live radar added value globally, when the gauge was recently wet, or when echoes were rising over a dry gauge. Blocked cross-validation selected the unchanged +15 forecast after ties. The fixed 788-case selection score stayed at 0.01026259. [Fit results](mixture-lock.json) · [Selection scores](mixture-selection.json)

The first prospective issue was written at 01:48:30 for a scheduled issue at 01:50 Jerusalem time. All four requested radar frames arrived. The station history available by the cutoff was incomplete. The +5 and +15 challenger probabilities were 3.45% and 0.81%, for 01:55 and 02:05. Forecast and retrieval timestamps are immutable inputs to a separate station verification. These forecasts were awaiting observations at report time. [Forecast receipt](shadow/20261207T2350Z.json)

For the next run, record another prospective forecast and verify mature issues. Investigate the March 14 false alarm in the surrounding radar field and compare it to other dry targets with strong echoes. A preselected six-week winter 2024 archive probe returned HTTP 404 at all three sample times (January 1 after retry), so a bulk download is unwarranted. [Next calendar and receipt protocol](next-calendar.md)
