# Serving replay of the +15 radar adjustment

[One Coast dataset](../coast-history/SPLITS.md) supplies all matched rows. **Benchmark** identifies the 561 issues used for model selection. **Cutoff fit** identifies the 656 issues used for fitting rain decisions. Scores on those rows are diagnostic.

**Superseded.** Retire #68 without merging its serving path. [The controlled comparison](../81-wet-center/README.md) selected quarter-weight mean through +30 for verification. The findings below record the earlier experiment.


The serving predictor reproduces the [Phase 77](../77-radar-intensity/README.md) result. Its largest benchmark gain comes from +15. V7 still scores better during observed heavy rain and short bursts.

[Results and fitted cutoffs](results.json) · [Benchmark](../coast-benchmark/DECISIONS.md) · [Serving contract](../../serving/UNIFIED.md)

## What changed

For a matching Coast issue, use the [Phase 76 midpoint](../76-station-calibration/README.md) between v7 and complete-window station wet shares at all three future anchors. Only +15 uses the radar adjustment. Multiply wet share k (0 through 3) by exp(k × 0.21514584 × (√rank − 1.62316928)) and renormalize. Use the full precision constants in the predictor. Keep the existing +30 and +60 regional blends of class masses. Intermediate intensity follows its two bounding anchors.

Reuse the current grid projection at the station before the two-cell crop. A clear scan has rank zero. A missing or invalid rank on a matched issue fails prediction. A missing or unmatched station leaves the entire regional forecast intact. No new data fetch, client option or public rank field is needed.

## Matched RPS

Score the actual phone reader distributions at Now, +15, +30 and +60 with the fixed training-only v7 translation. Compare against the same complete five-minute windows using the strongest three-minute mean. Each anchor has weight ¼. Lower normalized five-category RPS wins. We kept the Phase 77 rule fixed for this replay.

| Lead | Benchmark v7 | Benchmark candidate | Cutoff fit v7 | Cutoff fit candidate |
|---|---:|---:|---:|---:|
| Now | 0.05665810 | 0.05665810 | 0.01721663 | 0.01721663 |
| +15 | 0.05625490 | 0.05470986 | 0.02284761 | 0.02089193 |
| +30 | 0.06734859 | 0.06750752 | 0.02640938 | 0.02520640 |
| +60 | 0.08113257 | 0.08093092 | 0.02808912 | 0.02690409 |
| **Mean** | **0.06534854** | **0.06495160** | **0.02364068** | **0.02255476** |
| Issues | 561 | 561 | 656 | 656 |

The official benchmark v7 score is 0.06534854161850. Rebuilding v7 gave 0.06534854161409. The official difference is −0.00039694 (−0.61%). The cutoff fit difference is −0.00108592 (−4.59%). The results file labels the rebuilt v7 forecast `total_center` and the candidate `half_near`.

Paired 95% intervals from 10,000 whole-group resamples were [−0.000608, +0.000146] benchmark and [−0.002140, −0.000031] cutoff fit. Every single group omission favored the candidate against v7. Only four benchmark and three cutoff fit groups contained future rain. Phase 77 explored schedules for both roles. This replay checks implementation on the same evidence. The intervals exclude selection uncertainty.

## Heavy rain and brief bursts

| Diagnostic | Benchmark v7 | Benchmark candidate | Cutoff fit v7 | Cutoff fit candidate |
|---|---:|---:|---:|---:|
| Heavy+ Brier across all anchors | .054009 | .053603 | .013240 | .011743 |
| RPS on actual future Heavy+ | .341731 | .369432 | .398347 | .418712 |
| RPS on future brief bursts | .263283 | .280134 | .238980 | .255832 |

On benchmark rows, the 1,247 dry future windows contribute −0.001378 to the change in overall RPS. The 230 rainy windows with a dry center contribute −0.000573. The 206 with a wet center contribute +0.001554. These three contributions sum to the net −0.000397 after rounding. Now contributes zero. The slices below overlap those groups.

On actual Heavy+ windows (113 benchmark, 25 cutoff fit) RPS rises 8.11% and 5.11%. On brief bursts (50 and 19 windows) it rises 6.40% and 7.05%. These contain one or two heavy minutes and at least one dry minute. The peak-three label can be below Heavy. Multiple forecasts can cover one storm. Treat these as diagnostic slices. Do not claim a better burst warning.

## Serving parity

- Rebuilt each full grid from four archived frames. Reused archived station occurrence forecasts. Simulated grid and station publication at issue +10 and +20 seconds and compilation at +30 seconds. This checks matched forecasts only. It does not measure real receipt coverage or regenerate the upstream station expert.
- All 1,217 square-root ranks equaled the pinned panel values. Compared 13 five-minute leads × 5 probabilities × 1,217 issues with research anchors and independently interpolated wet masses using archived rain probabilities. Maximum absolute error was 9.29 × 10⁻⁹, including 1.12 × 10⁻¹⁶ or less at +15. The replay rejects errors above 10⁻⁷. Now probabilities, rain probabilities and current rain decisions were identical between serving implementations on all applicable rows.
- In an isolated serving copy, selected the candidate with the matching predictor key and current numeric thresholds. Exercised the publisher and public Worker with in-memory storage, repeating each publication. High and low projected rank plus missing station × two locations × 13 leads gave 78 matching phone and Worker rows. Maximum probability difference was zero. The missing station case waited for the collection deadline.
- Local full-grid prediction on a strong matched issue took 61.6 ms median for v7 and 62.2 ms for the candidate across 30 alternating runs each after two warmups. This excludes grid construction and network time. Concurrent replay load limits precision. Jetson latency remains unmeasured.

## Release decision

The decision pipeline returned `pending_approval`. The benchmark converts native probabilities for scoring only. The isolated replay keeps current decision cutoffs to identify any effect of intensity alone. The F1 refit suggests 0.552275 at Coast +15 versus 0.574860 in production. The Coast Now diagnostic cannot replace the regional Now cutoff. No cutoff was applied to production.

If approved, complete product and lead threshold fitting, refresh the registered reference, and switch the single configuration, policy, publisher and readers together. Changes to the predictor require a coordinated migration. Keep v7 available for rollback.

## Reproduce

Use the archived implementation at commit `70d6c8606eab9c2e813ddcef60f2f3b3031f0e24` from `refs/pull/68/head` in a separate worktree. Run the commands below there. The current tree retains the findings and aggregate results only.

Use the same private matched panel, v2 radar archive and two receipt ledgers as Phase 72 and the benchmark. Keep per-issue output outside Git. The runner checks input identities, issue order, rank parity and serving outputs.

```sh
uv run --locked python research/coast-benchmark/freeze_rate.py "$PANEL"
r=research/78-near-serving
uv run --locked python "$r/serve_replay.py" "$PANEL" "$V2" "$RECENT" "$LATEST" .radar-week/run78
cmp "$r/results.json" .radar-week/run78/results.json
uv run --locked python -m unittest discover -s serving
```
