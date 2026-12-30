# Multi-source rain forecasts for Tel Aviv

**Keep the live radar alert and the existing radar-only research leader.** Adding station wind, balloon winds and numerical forecasts improved 15-minute CSI on selection. The improvement reversed on both independent calendar panels. The best result for someone leaving home was a different forecast target: when the radar pixel is dry now, will it show rain at any of the next three five-minute scans?

[Open the interactive comparison](../../research/06-fusion/joined/comparison.html)

## Exact rain location

CSI is hits divided by hits plus false alarms plus misses. Each score gives the central 10 × 10 km around Tel Aviv 60% weight and the remainder of the 40 × 40 km grid 40%. The live model smooths radar extrapolations. The previous research leader also accounts for recent storm growth and decay. The new finalist combines a radar-motion ensemble, a bounded surface-wind adjustment and alert thresholds that depend on GFS and upper-air wind.

| Evaluation (matched forecasts) | Model | 15 min | 30 min | 60 min |
|---|---|---:|---:|---:|
| Selection (580) | Live / previous / new | .5397 / .5626 / .5678 | .3913 / .4099 / .4173 | .2049 / .2273 / .2346 |
| Oct–Nov 2025 and Mar–Apr 2026 (156) | Live / previous / new | .7062 / .7094 / .7068 | .6300 / .6521 / .6574 | .2348 / .2613 / .2589 |
| Oct–Nov 2026 (255) | Live / previous / new | .5353 / .5604 / .5467 | .3495 / .3726 / .3597 | .2293 / .2486 / .2494 |

At 15 minutes the new model's change versus the previous research leader was −.00258 (paired 95% two-day block interval −.00933 to +.00093), then −.01373 (−.01898 to +.00687). Versus live it gained .00067 and .01140, with both intervals crossing zero. Full nine-frame coverage was 156/222 (70.3%) and 255/335 (76.1%). The gate was 80%. Thirteen and seven dates respectively contained central rain at the verifying 15-minute scan. Relaxing the full-sequence requirement yielded 169 and 278 paired 15-minute cases. On the separate exact +20 and +25 targets, gains of .0053 and .0092 in the first period became losses of .0180 and .0211 in autumn. [Registration](STEERING.md) · [Decision, uncertainty and source removal tests](../../research/06-fusion/joined/final-assessment.json)

## What the experiments changed

| Experiment | Observation |
|---|---|
| Rain gauges, humidity, pressure and wind | The selection changes were −.00274 for recent gauge rain, +.00074 for humidity, −.00138 for pressure tendency and +.00233 for a coastal wind adjustment. Wind applied at all leads lost .01381 at one hour on the older diagnostic winter. Limiting the wind adjustment to an 8 km coastal band reduced the damage on both new panels, but lost to the baseline in both. [Stations](../../research/06-fusion/surface/README.md) · [Coastline results](../../research/06-fusion/coastline/results.json) |
| Satellite cloud imagery and rain estimates | Tested cloud brightness, motion, trend, texture, upstream imagery, water vapour, daylight colour and satellite-derived precipitation. The development-winning infrared trend lost .00247 on selection. The satellite rain adjustment prevented 49 central false alarms and introduced 45 extra misses on selection, for a weighted loss of .01108. [Satellite experiments](../../research/06-fusion/satellite/REPORT.md) |
| Lightning | The fixed regional rule gained .00684 on selection. On the independent 15-minute comparisons it gained .00133 with 12 flash-positive starts, then lost .00417 with 13. At one hour the change also reversed between verification periods. [Independent replication](../../research/06-fusion/satellite/lightning-confirmation.json) |
| Airport reports and balloon profiles | A rule using airport rain and upper-air moisture gained .00194 on selection and lost .00054 on the older winter. Pooling near the verification time also helped predict reported rain at the airport; removing the prior airport report preserved the gain. [Airport and upper-air results](../../research/06-fusion/air/README.md) |
| Day-ahead numerical forecasts | Tested onshore and offshore precipitation, cloud, moisture, pressure, winds and instability. Offshore rain alone lost .00277 on selection. Removing numerical forecasts from the frozen finalist improved its 15-minute CSI by .00272 and .00070 on the two new panels. [Forecast provenance](../../research/06-fusion/nwp/README.md) |
| Architectures, calibration and training data | Evaluated 258 rule/architecture/training checkpoints and 20 weather-analog configurations. Selection chose the wind/ensemble blend with three conditional threshold adjustments. Adding the older winter to training produced the same best specification. Many checkpoints are correlated or identical. These are 278 comparisons, not 278 independent tests. [Design](../../research/06-fusion/joined/REGISTER.md) · [Locked model](../../research/06-fusion/joined/lock.json) |

At 15 minutes the first independent panel had 41 central false alarms removed and 9 added, alongside 39 new misses and 2 recovered. Of the 39 new misses, 15 showed no echo at the same pixel at either +10 or +30 minutes. In autumn the model recovered 18 misses and introduced 2, but added 62 false alarms and removed none. Of the added false alarms, 38 were also dry at both +10 and +30. A single autumn scan on 18 October accounted for 25 new central false alerts. Spatially adjacent errors from the same storm are related. Every changed pixel has its preceding scans and verifying sequence in the compressed case exports. [Visual error atlas](../../research/06-fusion/joined/error-atlas.png) · [First panel](../../research/06-fusion/joined/fresh-changed-pixels.csv.gz) · [Second panel](../../research/06-fusion/joined/second_core-changed-pixels.csv.gz)

## Two tests that match the user's decision

**Rain at any time over the next 15 minutes.** Restrict evaluation to locations dry in the latest scan. An alert is correct if any of the +5, +10 or +15 scans shows an echo at that pixel. Compare consulting only the endpoint, combining the three existing alerts, and using the maximum radar score with a cutoff of .30 chosen on development. On selection the three CSI scores were .471, .603 and .614. On the first independent panel they were .617, .702 and .711; in autumn they were .464, .477 and .483. Most of the gain came from using all three forecast times. The extra gain from optimizing the cutoff had a 95% interval of +.00027 to +.02078 in the first panel and −.00177 to +.0280 in the second. This measures rain echoes in a scan-relative window. [Counts and uncertainty](../../research/06-fusion/onset/results.json)

**Weather 15 minutes after checking the clock.** Compare the same radar-only model on exactly the same later observation with identical input scans, changing only its forecast horizon. When a scan is already five minutes old, the correct horizon is scan+20. With a ten-minute-old scan it is scan+25. Under the five-minute scenario, using the correct horizon gained .061 CSI on the first panel and .025 in autumn. Under the ten-minute scenario it gained .106 and .061. The autumn intervals crossed zero. These are assumed scan ages, not measurements of historical network latency. The CLI already compensates for observed age when forecasting one future time. A future window alert should likewise start its interval at the time the user checks. [Latency experiment](../../research/06-fusion/latency/results.json)

**The next 15 minutes from the clock.** A secondary replay applies the previously selected rules to all three verifying scans *after the check*, assuming the latest radar scan was already 5 or 10 minutes old. The last available scan had to show a dry pixel. For an age of 10 minutes, comparing the endpoint with the union of three existing alerts increased CSI from .638 to .683 (153 cases) and .435 to .480 (247 cases). Paired 95% intervals for the improvements were +.008 to +.109 and +.013 to +.055. For a 5-minute age, the corresponding scores were .615 to .707 and .455 to .479. The .30 tuning added little over combining the standard alerts in all four comparisons. These are repeated scenarios on the same panels and label radar echoes. [Clock-relative window scores and paired intervals](../../research/06-fusion/latency/window.json)

**Rain on the ground.** At Tel Aviv Coast, about 2.5 km from the requested location, the study used every wet five-minute gauge bin and sampled roughly one dry bin in thirty. Pooling nearby radar pixels and forecast times reduced weighted probability error (Brier, lower is better) from .01701 to .01486 and from .00565 to .00369 across two panels. First-bin detection went from 30/45 to 23/45 in the first period and 11/15 to 12/15 in autumn. A separate odds recalibration reached .00345 in autumn, with a paired interval for its gain over pooling that included zero. High-probability bins drew from very few rainy dates. An additional onset-rescue sweep recovered wet cases while introducing expensive false alarms. Ground data support scoring probabilities in parallel with the live system. They do not establish calibrated odds for the house. [Gauge outcomes and sampling](../../research/06-fusion/surface/README.md) · [Onset and calibration](../../research/06-fusion/surface/onset/README.md)

## Replay and limits

From the repository root with the research Python environment and archived inputs in place, run the following to regenerate comparisons from the frozen model. Each independent panel uses the same model. Historical imagery and observations were joined with modeled release delays. Actual archive timestamps describe the acquisition/observation time, and can differ from what a live client first received.

```sh
python research/06-fusion/joined/confirm.py selection replication fresh notice20 notice25 only15 only60 second_core second_notice20 second_notice25 second_only15 second_only60
python research/06-fusion/joined/analyze.py
python research/06-fusion/joined/atlas.py
python research/06-fusion/onset/study_onset.py
python research/06-fusion/latency/scan_age.py
python research/06-fusion/latency/window.py
```

The fresh panels are now scored and belong to the research record. A subsequent promotion decision needs additional unseen rainy periods or prospective forecasts with actual issue and receipt times.
