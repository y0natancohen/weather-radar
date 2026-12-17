# Research TODO

## Priority 1 · Location-aware forecasts across the Tel Aviv grid

Goal: one configured predictor for every GPS point in the supported area. Predict the probability and intensity of rain at Now, +15, +30 and +60 minutes. A working forecast for a location and evidence of accuracy there are separate deliverables.

- [x] Merge the single-champion contract and immutable publication path. [PR 44](https://github.com/y0natancohen/weather-radar/pull/44)
- [ ] Audit observed one-minute labels by station. Count complete wet and dry windows, storms and gaps. Keep missing minutes unknown.
- [ ] Reconstruct regional projections at each location. Reproduce the serving probabilities at Coast and compare the historical multisource benchmark on identical keys.
- [ ] Implement local radar, storm-direction and motion-dependent neighborhoods across the entire grid, including borders.
- [ ] Project station readings by distance, age and upwind position. Include GFS, METAR, Coast, Kfar Hayarok and other station observations. Verify each source by removing it and measuring the change.
- [ ] Fit earlier-only models and combine their out-of-fold probabilities. Compare the five-minute calibration, weighted radar, gauges, weather, ensembles and local conditional intensity alternatives.
- [ ] Test every eligible verifying site with its own inputs removed, all gauges absent and stations delayed. Report the distinction between missing input and exclusion from training labels.
- [ ] Run the candidate through ChampionPredictor on every supported cell. Check normalized class probabilities, rain decisions and forecast latency. Do not send additional provider requests.
- [ ] Report paired Brier, intensity score, precision, recall, F1, false alarms, misses, onset, cessation and uncertainty by lead. Identify all metric regressions.

## Priority 2 · Evidence for deployment

- [ ] Establish geographically independent wet and dry verification with whole-station exclusion. Never substitute ten-minute reports or inferred zeros for complete centered labels.
- [ ] Repeat the full comparison on received-by-issue inputs with publication deadlines, real fallback frequency and location coverage. Keep historical assumed lags separate.
- [ ] Verify calibration on matched out-of-training predictions. Run the approved decision pipeline before any release. List any missing evidence or ties before claiming an all-metrics win.
- [ ] Obtain explicit approval for evaluation or champion changes, run the independent review and CI, and verify one signed-out and one later scheduled issue after an approved release.

Update this list as each check finishes. Record reproducible results in the [decision ledger](experiments_log/DECISIONS.md) and the next question in the [roadmap](RESEARCH_ROADMAP.md).
