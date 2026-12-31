# Research TODO

## Unified Coast dataset

- [x] [Consolidate the historical data and recover observations through December 30](research/coast-history/README.md). Retain all source memberships. Keep the expanded rows outside official evaluation.
- [x] [Audit all 8,645 additions](research/coast-history/ELIGIBILITY.md). No new issue meets the current benchmark rules. Of 589 complete issues after the last benchmark issue, 160 pass the collection check and none has every auxiliary input.
- [ ] Recover archived airport reports, soundings and infrared observations for all independently scheduled issues. Recheck the full historical source inventory and sampling support for the 12 possible training additions. Keep missing values unknown.
- [ ] Compare unchanged published decisions with an offline cutoff sensitivity calculation on the full eligible schedule. The 1,501 extra stored forecasts include a single Heavy+ storm already used in development. Separate probability errors from decision errors. Report the influence of removing each storm and of requiring independent station reconstruction.
- [ ] If coverage supports a schedule revision, document the exact key differences and get approval before changing any role. Rerun every model on identical keys and preserve the registered reference.
- [ ] Automate incremental dataset maintenance and benchmark refresh. Version snapshots, deduplicate revisions, recheck gaps, monitor freshness and retry within provider limits. Keep benchmark changes separately reviewed and approved.

## Unified intensity

- [x] Retire the [radar-adjusted](research/78-near-serving/README.md) and [tapered](research/80-tapered/README.md) implementations after the [wet-center comparison](research/81-wet-center/README.md).
- [x] [Replay quarter-weight mean through +30](research/82-quarter/README.md) with full timelines, station fallback, Jetson timing, reader parity and the locked comparison.
- [x] [Promote quarter-weight through +30](research/82-quarter/RELEASE.md), review Jetson decisions, refit product cutoffs and replace the incumbent on the existing schedule.
- [x] [Migrate champion review to normalized RPS](research/coast-benchmark/REPLAY.md) on four equally weighted anchors. Keep the serving model and rain cutoffs unchanged.
- [x] [Compare station calibration eligibility](research/76-station-calibration/README.md) with both labels and unchanged occurrence. The fixed blend qualifies for review. Activation requires a separate decision.
- [x] [Compare radar-conditioned intensity](research/77-radar-intensity/README.md) with v7 and the 50/50 blend. The +15-only adjustment qualifies for review. V7 retains lower error on brief bursts.

### Follow-ups from [PR #73](https://github.com/y0natancohen/weather-radar/pull/73)

Use [quarter82_spatial](research/82-quarter/RELEASE.md) as the baseline. Keep one five-category forecast. Rank by [normalized RPS](research/coast-benchmark/DECISIONS.md) alone, weighting Now, +15, +30 and +60 equally. Use the [split review](#unified-coast-dataset) before claiming gains on independent storms. The matched observations informed research.

- [x] [Investigate rain occurrence](research/83-occurrence/README.md). Reproduced 56/138 Heavy+ and 30/69 burst misses across all matched forecasts. Separated wet probabilities, decisions and visibility. Keep current cutoffs.
- [ ] **Rain starting after a dry issue.** Compare a shared model with longer radar history and evolving motion against equal hour weights and shared motion. Check +60 onsets, dry false alarms and newly warned episodes alongside the four-anchor RPS. Keep the verified issue state diagnostic only.
- [ ] **Signal visibility.** Replay a timestamped indication of the next published positive target between exact rows. Check delayed and missing publications, clock skew, stale suppression and expiry. Separate local availability from actual render time.
- [ ] **Conditional intensity.** Explain why +15 burst RPS rose 8.92% on benchmark rows and 9.32% on cutoff fit rows versus v7. Hold wet probabilities fixed and measure how well the model separates light from heavy rain when wet. Check Heavy+ reliability, boundary Brier scores and dry-window errors. Count distinct events and storms alongside overlapping forecasts.
- [ ] **Burst modeling.** Compare joint duration and intensity training, shifted mean, shifted peak and a burst expert inside one ensemble. Include the [tapered reference](research/80-tapered/README.md). Test sensitivity to the weight of wet windows with a dry center. Report intermediate leads and storm-level uncertainty without adding another promotion score.
- [ ] **Coast +15 cutoff.** Validate 55.23% against 57.49% on new storms. The [656-issue refit](research/82-quarter/cutoffs.json) recovered three hits and added two false alarms. Check whether the small benchmark declines in pooled rain and onset F1 persist. Compare direct wet values with values reconstructed from the dry bar at inclusive cutoffs.
- [ ] **Jetson projection.** Reproduce the five cross-device flips at +25, +30, +35, +45 and +55 for both models. Identical grids gave 273 matching calls. Freeze decoded inputs, isolate motion and regional arithmetic, then estimate frequency on representative issues. Keep inclusive ties without offsets.
- [ ] **Transfer and calibration.** Check the training-only v7 conversion against independent gauges. Quantify how much the conversion affects ranking. Keep matched Coast, regional and station-unavailable results separate.
- [ ] **Publication delay.** Measure issue-to-display latency across scheduled forecasts. The [first scheduled release](https://github.com/y0natancohen/weather-radar/pull/73#issuecomment-8212774347) took 182 seconds to build locally. Separate radar arrival, computation, upload and public availability. Include delayed and missed issues in the [rolling forecast checks](#rolling-forecasts-between-published-times).

## Rolling forecasts between published times

[Five-minute rain evaluation](research/72-five-minute/README.md) · [Motion evaluation](research/73-motion/README.md) · [Rebuild both reports](research/73-motion/REPRODUCE.md)

V7 blends linear rain probability and the shared motion model equally at intermediate times. Compare future methods with that blend and linear interpolation.

- [ ] Replay actual page delays at one-minute resolution, including the 15-minute delay case. Measure the displayed Now row, all visible 15-minute steps, and coverage before expiry. Use complete centered gauge windows and report confirmed arrivals separately.
- [ ] On independent storms, compare the equal blend with a shared five-minute rain network that also sees the retrained dual-flow radar fields. Match training periods and compare with and without the registered Combined tracker. Score identical targets by Brier, split onset and continuing rain, and report storm-level uncertainty. Recheck transfer to matched Coast and other gauges.
- [ ] Profile the equal blend and dense dual-flow option across the full Jetson grid. Measure issue-to-publication time, memory, payload size and missed updates with existing provider limits. Check retry and expiry behavior.
- [ ] Report intermediate Brier changes and onset, continuation and cessation errors on confirmed arrivals. Rank any unified challenger by the four-anchor benchmark. Changes only to intermediate leads require separate review.

## Completed · Review the matched Coast +30 blend

- [x] [Explain the +60 gain and test transfer](research/66-coast-transfer/README.md) on the promoted v3 forecast. Compare the existing +15 and +30 leads and an exploratory +50 interpolation.
- [x] Compare 43.07% versus 21.53% radar at +30. Select 43.07% and refit the matched rain cutoff on 626 complete outcomes. Keep the approved +60 forecast fixed.

## Regional release · [Completion and promotion plan](research/70-dual-hour/COMPLETION.md)

- [x] Compare transition models, neural networks, standalone echo tracking, delayed scans and auxiliary weather. [Findings and limitations](research/68-transfer/FINDINGS.md)
- [x] Export the fixed +15 and +30 candidates and run the regional decision on identical eligible issues. Keep matched Coast and regional +60 unchanged.
- [x] Evaluate the separate +60 neural hypothesis against both the grid and the current matched Coast blend. Keep tracker and scan-age decisions separate.
- [x] Recover the newly complete 2 / 2 / 5 regional targets and one matched Coast forecast. Check the [short-lead](research/69-regional-release/README.md) and [hour](research/70-dual-hour/README.md) results.
- [x] Verify #57 radar recovery at `6f1ac6a` with a scheduled 08:05 UTC issue on December 18.
- [x] Merge #54 as `6e45020` and verify main CI.
- [x] Verify the recovered 08:45 and scheduled 08:50 UTC issues for #54 with v4 unchanged.
- [x] Verify #55 at `e9b3761` and its scheduled 09:30 UTC issue. Keep v4 as the prior release for that decision.
- [x] Verify #56 at `28bb5e9` and its scheduled 09:50 UTC issue. Keep v5 as the current rollback target.
- [x] Record the [deployment and cleanup procedure](research/70-dual-hour/COMPLETION.md#documentation-and-cleanup). Keep rollback material and private reproduction inputs outside Git.

## Next experiments · [Protocol and success criteria](research/70-dual-hour/COMPLETION.md#research-queue-for-the-next-agent)

- [ ] Check corrected revisions against the production source store at each issue time.
- [ ] Test +30 onset recovery and +60 continuing rain separately on paired storms.
- [ ] Compare coverage and accuracy after #57 at identical targets, then check off-site wet and dry labels.
- [ ] Register one independent mean FSS challenge only on an unopened window with adequate storm support.

## GPS research · Train one predictor on the inputs available at issue time

The [December 17 calibration](research/location/CALIBRATION.md) found the largest loss at +60. On the extended holdout the current Coast forecast scored .108556 at +60, the joint model .121322 and the standalone model .129457. Lower Brier is better. The joint model still needs the Coast forecast. The standalone model is the candidate for retiring both existing predictors.

### 1. Build the training replay

- [ ] Reconstruct earlier training issues from raw revisions. Select the latest version received by issue time. Record observation age, source availability, issue coverage and reasons for exclusion. Separate reconstructed delays from measured receipts. Never sample training delays from the evaluation period.
- [ ] Generate features for radar sequences ending 10, 15, 20 and 25 minutes before issue. Advance projections to the same target times. Preserve episodes with missing scans for coverage reporting.
- [ ] Represent gauge gaps, missing humidity or wind, incomplete METAR reports and missing GFS low cloud explicitly. Fit any imputation on the training fold. Check availability flags vary during training and measure sensitivity to each outage.
- [ ] Keep every location and lead for an issue in the same chronological partition. Preserve the centered five-minute target and dry separation. Keep the December observations as retrospective diagnostics and report each storm separately.

### 2. Compare training choices

- [ ] Start with the fixed standalone model. Train with each source delay or outage separately, then combine the changes. Test dropping the GFS cloud field independently of accepting older stations. The previous experiment changed both at once.
- [ ] Compare a dedicated +60 predictor with a shared model that uses lead-specific coefficients. Keep both inside the same predictor interface. Examine overprediction after rain stops and missed onset. Check dry periods and continuing rain separately.
- [ ] At Now and +15, test local echo growth, decay, scan age and upwind rain. Measure misses at the current false-alarm count. Revisit the December 3 04:10 and 05:40 UTC Coast issues alongside the dry December 2 08:00 issue.
- [ ] Compare with the current Coast and regional controls, the joint model and the recalibrated incumbent. Fit the probability map on earlier predictions only. Test it on separate storms before considering it for release. Refit each model's F1 thresholds separately from probability calibration.

### 3. Check transfer and operating cost

- [ ] Obtain explicit wet and dry one-minute records at Bet Dagan and an inland site. Check clocks, heartbeats, gaps, resets and totals. Exclude each target sensor and all aliases during fitting and inference, then compare with all sources on identical issues. See the [source audit](research/location/TRUTH.md).
- [ ] Report paired Brier by horizon and across future leads, intensity RPS, reliability, precision, recall, false alarms and misses. Record changes in forecast coverage, including late and incomplete issues. Distinguish GPS coverage from verified accuracy.
- [ ] Demonstrate a full-grid standalone prediction with both old probability predictors disabled. Test boundaries, stale packets, retries, concurrent refresh, memory and latency on the target host. Reuse one forecast per issue for every GPS lookup within the five-minute deadline.

## Completed · Calibration and input availability

- [x] Replay the [exact and extended radar panels](research/location/CALIBRATION.md) using received revisions. Count usable scans and missing source groups. The archive lacked low-cloud readings in every GFS revision.
- [x] Fit separate decision thresholds on earlier issues and score the later holdout. Compare the trajectory, standalone, joint and current forecasts. Test probability recalibration separately. Retain the current release.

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

## Before a release

- [ ] Establish geographically independent wet and dry verification with whole-station exclusion. Never substitute ten-minute reports or inferred zeros for complete centered labels.
- [ ] Repeat the full comparison on received-by-issue inputs with publication deadlines, real fallback frequency and location coverage. Keep historical assumed lags separate.
- [ ] Verify calibration on matched out-of-training predictions. Run the approved decision pipeline before any release. List any missing evidence or ties before claiming an all-metrics win.
- [ ] Obtain explicit approval for evaluation or champion changes, run the independent review and CI, and verify one signed-out and one later scheduled issue after an approved release.

Update this list as each check finishes. Record reproducible results in the [decision ledger](experiments_log/DECISIONS.md) and the next question in the [roadmap](RESEARCH_ROADMAP.md).
