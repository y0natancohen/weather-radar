# Forecast experiments after input repairs

Start with replay fidelity. Then test whether a spatial correction can preserve rain detections while reducing false alarms. These are planned experiments. The directories below describe future work.

## December 17 priorities

Use the [reproduced hybrid](../coast-transfer/README.md) as a control. Compare three Phase 59 variants first. Test spatial averaging at Now, adding local rank at +15 and changing the mapping for the longer-lead neighborhood correction. Separately test local rank trends, motion-dependent widths, older received scans and age-aware station weights. The eighth comparison combines complementary corrections using chronological out-of-fold probabilities. Score any combination against every parent. The longer research program below is independent of release timing.

## Shared contract

The coordinator owns the split manifest and the [official scorer](../coast-benchmark/README.md). Use [five complete gauge minutes](../rain_target.py) centered on each Coast target. Never fill missing readings with zero. Keep Now separate. At +15, +30 and +60, rank by equal-lead mean Brier on all 1,683 registered evaluation rows. Keep grid comparisons separate from Coast. Report five-class ranked probability score against the served grid and Phase 43 for intensity experiments.

Fit on the 1,333 training issues. Form three expanding chronological validation folds with whole storms, keeping all leads together. Purge overlapping input and verification windows. Fit preprocessing, calibration and blend weights inside each fold. Record any earlier overlap with frozen model training. Only 144 of 3,999 training labels are wet. Report unsupported folds and stop fitting an arm when a required class is absent.

Record each arm's input hashes, software revision, seed, cutoff, fallback and budget before running. Save one prediction per issue and lead, plus separate source ages, failure codes, latency and peak memory. Reject duplicate keys, future receipts, invalid probabilities and changed hashes. Preserve failed runs. Score live-only inputs separately when frozen snapshots lack them.

## Stage 1 · Establish replay fidelity

The replay worker owns the proposed `research/61-receipt-replay/`. Finish these checks before launching training.

| ID | Experiment | Control and decision |
|---|---|---|
| 01 | Reconstruct Phase 51 from [archived snapshots](../coast-benchmark/previous_experiments.py). | Match each incumbent probability within 1e−12 and reproduce 0.121990911872. Stop on mismatch. |
| 02 | Replay the original published packet, then the same issue using only ledger revisions received by issue. | Report direct-versus-cache differences and missing inputs by source. Inject late corrections, duplicates, timeouts and corrupt tiles. Verify restart and retry behavior. |
| 03 | Compare the strict radar quartet with the newest complete quartet ending 10, 15, 20 or 25 minutes before issue. | Project from actual scan time. Keep issued Phase 51 when none qualifies. Report full-schedule error and coverage by age, including wet cases. |

Use [Phase 53](../53-input-freshness/RESULTS.md) for availability checks. Historical assumed delays and measured receipt times answer different questions.

## Stage 2 · Run three workers in parallel

Each worker owns its named subdirectory under the proposed `research/62-forecast-lab/`. Share read-only snapshots and disjoint result directories. The coordinator reserves evaluation labels until candidates are frozen.

| ID | Worker | Experiment and controls |
|---|---|---|
| 04 | Stations | Compare Kfar removed, exact −30-minute history and latest eligible history with age and completeness features. Keep original timestamps. Simulate measured delays from earlier receipts only. |
| 05 | Stations | Compare an all-feeds fit, random station masking and an outage specialist trained on observed missingness patterns. Test complete inputs, temporary outage and strict physical-station holdout, removing aliases throughout fitting. |
| 06 | Stations | Test municipal and permitted personal gauges as extra supervision, inference inputs, both or neither. Use separate native-interval training heads. Reserve independent stations for verification. |
| 07 | Stations | Audit observed CAVOK versus unknown, previous-day GFS cloud coverage, infrared changes and soundings. Compare one-source refits with fixed-model masking. Check live availability, vintage, units and zero coefficients separately. |
| 08 | Radar | Reproduce the Coast transfer center and Gaussian controls with widths 1, 2.5, 4 and 7 pixels. Compare against uniform averaging. Verify flat patches leave the spatial correction neutral. |
| 09 | Radar | Compare isotropic averaging with kernels elongated along estimated flow and across it. Hold kernel area fixed. Use isotropic weights when motion is indeterminate. |
| 10 | Radar | Compare current optical flow against OpenCV Farnebäck using identical crops and projections. Add a four-member velocity perturbation control. Count every invalid field and score fallback. |
| 11 | Radar | Test whether upstream growth prevents +15 misses and receding echoes reduce +60 false alarms. Compare against the fixed spatial correction. Use only issue-available predictors. Gauge transitions define reporting slices only. |
| 12 | Models | Compare pooled L2 logistic offsets, lead-specific offsets and unchanged Phase 51. Check calibration slope and mean predictions separately for wet, dry and active weather. |
| 13 | Models | Compare shallow scikit-learn histogram gradient boosting with experiment 12 using the same features. Test 3 and 7 leaves. Evaluate leave-one-family-out refits and inference outages. |
| 14 | Models | Train a compact U-Net on earlier four-frame radar sequences to predict future echo at steps 2, 5, 8 and 14. Compare to optical flow. Mask absent auxiliary targets. |
| 15 | Models | Freeze the encoder from 14, then test joint training. Compare matched-compute gauge-only and full gauge-only controls. Retain gauge labels when future radar is missing, following [Phase 48 experiment 8](../48-source-roles/RESULTS.md). |
| 16 | Models | Pilot [LDCast](https://github.com/MeteoSwiss/ldcast) only after verifying license, checkpoint hashes, resolution and intensity conversion. Compare with 10 on the same training origins. Stop if wet coverage or numerical validity fails. |

Use the [Coast transfer study](../coast-transfer/README.md). Reproduce its fixed correction (0.121221) and hybrid (0.120505) before extending them. The hybrid lost four detections and avoided ten false alarms above 50%. These inspected scores guide diagnostics.

## Stage 3 · Combine and confirm

**17 · Coordinator.** Select at most one finalist per worker from training folds. Compare nonnegative blend weights summing to one against the fixed correction, hybrid and Phase 51. Fit weights on out-of-fold predictions only. Freeze one candidate before opening the nine-date evaluation. Report all controls and every loss.

**18 · Independent verifier.** Replay the frozen candidate and incumbent on available issues. Check publication times, receipt eligibility and gauge completeness. Report paired differences by storm, a 95% block interval, missing coverage, onset, cessation, continuing rain, detections and false alarms. Rank by overall paired Brier alone. Retain the incumbent on a tie or loss. Apply the [F1 decision pipeline](../coast-benchmark/DECISIONS.md) to the winner before publication. Follow [review and approval rules](../../AGENTS.md) for any evaluation or champion change.

## Proposed compute limits

- Cache each 96 × 96 rank crop once. A filename census before January 2026 found 32,876 possible input quartets and 23,862 with all four radar targets. Validate clocks, conflicts and image decoding with [Phase 32](../32-maximum/radar.py) before counting usable windows.
- On the 15-core, 24 GiB workstation, use eight extraction processes or three workers with three cores each. Limit BLAS and OpenMP to one thread per process. Run one Metal job at a time. Pause before exceeding 16 GiB aggregate experiment memory or 30 GiB scratch space.
- Budget two wall hours per CPU study and eight per neural study. Use seeds 61, 62 and 63. Pilot 64 training origins first. Stop neural training after three epochs without validation improvement, up to 20 epochs. Keep incomplete runs separate.
- [Phase 56](../56-radar-ensembles/RESULTS.md) measured 46.14 seconds per initialized 50-step member. Four members over 1,894 issues would take about 97 hours sequentially at that rate. Cap experiment 16 at two hours for feasibility. No paid compute or production-device training.
