# Research TODO

## Next priority · Close the gap on later storms

- [x] [Fit and test issue-time rain thresholds](research/location/CALIBRATION.md) for the joint, standalone and current forecasts on matched issues.
- [ ] Train with realistic gauge delays, incomplete airport reports and older radar. Isolate each change. Focus on +60 probability reliability and missed Now rain. Compare against the recalibrated incumbent.
- [ ] Test the shared probability map on a time-separated panel. Rebuild its matching threshold policy before considering a release.

- [ ] Improve ranking with local echo growth and decay, radar age and upwind station innovations. The best [December 17 blend](research/location/RESULTS.md) could not cut both misses and false alarms at those two horizons even with hindsight. Separate rain onset, ongoing rain and rain ending.
- [ ] Obtain explicit wet and dry one-minute logger records at Bet Dagan and an inland site. Check the clock, heartbeat, resets and totals. Exclude the target sensor and its aliases from every training and inference feature. See [the source audit](research/location/TRUTH.md).
- [ ] Reconstruct native receipt-time packets with all station histories, METAR rain semantics and both GFS low-cloud fields. Measure exact scan coverage and implement an age-aware alternative for late radar. Compare the full trajectory model with and without the forest and distance-based Coast correction. Calibrate each independently.
- [ ] Test continuity at Coast and at the boundaries, exact probabilities, all-source and outage behavior, CPU and memory on the target host, and the five-minute deadline. Require zero additional provider calls per GPS lookup.

## Completed · Location-aware forecasts across the Tel Aviv grid

The goal is one configured predictor for every GPS point in the supported area. Predict the probability and intensity of rain at Now, +15, +30 and +60 minutes. A working forecast for a location and evidence of accuracy there are separate deliverables.

- [x] Merge the single-champion contract and immutable publication path. [PR 44](https://github.com/y0natancohen/weather-radar/pull/44)
- [x] Audit observed one-minute labels by station. Count complete wet and dry windows, storms and gaps. Keep missing minutes unknown.
- [x] Reconstruct regional projections at each location. Reproduce the serving probabilities at Coast and compare the historical multisource benchmark on identical keys.
- [x] Implement local radar, storm-direction and motion-dependent neighborhoods across the entire grid, including borders.
- [x] Project station readings by distance, age and upwind position. Include GFS, METAR, Coast, Kfar Hayarok and other station observations. Verify each source by removing it and measuring the change.
- [x] Fit earlier-only models and combine their out-of-fold probabilities. Compare the five-minute calibration, weighted radar, gauges, weather, ensembles and local conditional intensity alternatives.
- [x] Test every eligible verifying site with its own inputs removed, all gauges absent and stations delayed. Report the distinction between missing input and exclusion from training labels.
- [x] Run the candidate through ChampionPredictor on every supported cell. Check normalized class probabilities, rain decisions and forecast latency. Do not send additional provider requests.
- [x] Reproduce the strongest probability blend through a single full-grid predictor. Omit uncalibrated alerts. [Joint replay](research/location/RADAR.md#joint-replay)
- [x] Report paired Brier, intensity score, precision, recall, F1, false alarms, misses, onset, cessation and uncertainty by lead. Identify all metric regressions.

## Priority 2 · Evidence for deployment

- [ ] Establish geographically independent wet and dry verification with whole-station exclusion. Never substitute ten-minute reports or inferred zeros for complete centered labels.
- [ ] Repeat the full comparison on received-by-issue inputs with publication deadlines, real fallback frequency and location coverage. Keep historical assumed lags separate.
- [ ] Verify calibration on matched out-of-training predictions. Run the approved decision pipeline before any release. List any missing evidence or ties before claiming an all-metrics win.
- [ ] Obtain explicit approval for evaluation or champion changes, run the independent review and CI, and verify one signed-out and one later scheduled issue after an approved release.

Update this list as each check finishes. Record reproducible results in the [decision ledger](experiments_log/DECISIONS.md) and the next question in the [roadmap](RESEARCH_ROADMAP.md).
