# Do the new feeds improve Tel Aviv Coast rain forecasts?

A March-trained correction lowered the historical Brier score of the serving Coast binary model by 1.38%. Using the correction at full strength lowered it by 2.30%. Both raised error on the first 480 verifiable forecasts archived by the Jetson. Every one of those outcomes was dry. The initial study recommended retaining the champion pending new wet weather. The production decision below promotes the full correction based on its lower overall historical error.

## Production release

The production policy uses the full correction on active leads and the Phase 49 probability on quiet leads. The existing direct radar and station publisher obtains the baseline from the Phase 49 scorer. In the same job it reads auxiliary inputs received by the issue time, applies the frozen March weights and writes the three leads atomically to `coast.json`. The public publisher reads that file. If the source database is missing, the publisher records the fallback reason and retains the Phase 49 identity. Missing individual features use the indicators learned in training.

Install the release at `~/.local/share/weather-radar/coast-phase51` and use [the Coast cron entry](../../serving/coast-client.cron). The collector must continue writing to the existing source archive. The scorer endpoint reports the baseline identity. Check the issued snapshot's model, fit SHA-256 and timestamp to identify the production model. Recompute its probabilities with `forecast(snapshot["phase51"]["packet"], snapshot["phase51"]["active"], load_fit(), full_strength=True)`. Match the resulting values and issue time to the public API. Restore the previous Coast cron entry for rollback.

## Issued forecasts through December 16

At the December 16, 2026 19:45 UTC snapshot, full-strength Phase 51 had **1.59% lower overall Brier error** than the Phase 49 baseline saved at the same issue. This compares the probabilities actually issued by the Coast publisher against the embedded baseline. The evaluation uses the original fit and finalized ten-minute gauge outcomes. [Paired scores](issued-20261216.json)

| Lead | Forecasts | Wet outcomes | Phase 49 | Phase 51 |
|---|---:|---:|---:|---:|
| +15 min | 594 | 31 | 0.036188 | 0.036027 |
| +30 min | 591 | 33 | 0.042293 | 0.041805 |
| +60 min | 585 | 32 | 0.048490 | 0.047116 |
| Equal-lead mean | 1,770 | 96 | 0.042324 | 0.041649 |

The exporter found 1,112 Phase 51 issues. All 3,336 probabilities matched the released fit within 1e-12. At the cutoff, 594 issues contributed at least one finalized forecast. The remaining 1,566 forecast/lead pairs lacked a complete finalized outcome. No scored pair required fallback.

All 96 wet outcomes came from **one December 14 storm**. The gauge recorded 69 wet minutes between 02:25 and 07:44 UTC with complete readings and six observed dry hours on both sides. Leads and adjacent ten-minute windows overlap. Across wet rows, mean squared error fell from 0.619783 to 0.606948. Across 1,674 dry rows it rose from 0.009175 to 0.009201. Treat this as early evidence and repeat the comparison as independent storms accumulate.

The earlier Phase 49 replay contains 954 finalized, entirely dry pairs. Full strength scored 0.001024 against 0.000754 for Phase 49. The report keeps this simulation separate from the issued forecast comparison.

## Matched historical comparisons

Each row compares the same issue times, leads and Coast gauge outcomes. The score is the mean of the three lead-specific Brier scores. Lower is better. “Half correction” is the primary model specified before scoring. “Full correction” is a prespecified secondary model using the same weights.

| Evaluation period | Forecasts | Wet outcomes | Serving champion | Half correction | Full correction |
|---|---:|---:|---:|---:|---:|
| Nov 23–Dec 6 replay | 10,590 | 1,230 | 0.058501 | 0.057697 | 0.057167 |
| Dec 7–8 replay | 1,566 | 84 | 0.046299 | 0.045622 | 0.045162 |
| Combined historical replay | 12,156 | 1,314 | 0.056927 | 0.056140 | 0.055619 |
| Early Jetson archive, through Dec 11 at 08:32 Israel time | 480 | 0 | 0.008494 | 0.009446 | 0.010560 |

At +15, +30 and +60 minutes, the half correction reduced historical Brier from 0.043836 to 0.043297, 0.054994 to 0.054620 and 0.071952 to 0.070502, respectively. Across 5,863 active-weather forecasts, Brier fell from 0.115559 to 0.113940. On active wet outcomes mean squared error fell from 0.390894 to 0.376408. On active dry outcomes it rose from 0.037022 to 0.039078. Quiet forecasts are identical by construction.

The historical test includes ten wet issue dates. Nearby targets and leads overlap. A paired bootstrap resampling whole UTC issue dates gave a 95% interval of 0.000012 to 0.001803 for the primary model’s absolute overall improvement. The lower bound is close to zero. Earlier champion studies have already used these dates, and the historical replay approximates source arrival times.

## Which sources helped?

The fit used 2,897 active forecasts from March 7–31. The outcome was rain measured by the Coast gauge. Each model used the same five-station and radar baseline. Each source-removal comparison refit the correction on the same March rows. This study tests auxiliary data as inference inputs and keeps the training labels fixed.

| Model | Combined historical active Brier |
|---|---:|
| Serving champion | 0.115559 |
| Recalibrate champion probabilities alone | 0.114916 |
| Half correction without previous-day GFS | 0.114603 |
| Half correction without airport observations | 0.113949 |
| Half correction with all available feeds | 0.113940 |
| Pass auxiliary fields to existing champion experts without refitting | 0.113858 |
| Full correction | 0.112869 |

Previous-day onshore and offshore GFS forecasts made the clearest incremental contribution. Airport observations added little across the two periods combined. The March archive lacked usable satellite infrared and upper-air soundings on training rows, so the fit learned zero weights for those inputs. Passing fields directly to the existing experts helped in aggregate and lost on December 7–8. The municipal network remains a separate phase 50 study.

## Jetson verification

The read-only snapshot contained 173 issued slots and 168 auxiliary packets. Complete ten-minute Coast gauge windows verified 480 forecast/lead pairs at 164 issue times. Another 39 had incomplete or future windows. Fifteen scored rows used the champion because the auxiliary packet was unavailable. The Jetson had recorded the issued champion probability and source inputs at forecast time. We computed the challengers’ probabilities afterward. All 480 gauge labels were provisional at the snapshot time.

The forward comparison started December 11 at 09:00 Israel time. Its scorer uses the fixed fit, original issue-time packets and gauge revisions frozen on the second UTC calendar date after the window ends. The primary fit file has SHA-256 `398754e6c914ae81ccc19073b0bbadc5d15bf1a77c5e6985c19a0ce345f19c43`. [Protocol](PROTOCOL.md) · [Weights](fit.json) · [All historical scores](scores.json) · [Early Jetson scores](initial-live.json)

## Reproduce

From the repo root, use the existing phase 47–49 cache directory as the argument to the historical replay. On the Jetson, run the export under its ledger-owning account and redirect its compressed standard output to a private file. Run the scoring command in the research environment. The cutoff below reproduces the December 16 report from a ledger that retains the observations and forecasts. Omit `--as-of` for a current export. Omitting `--forward` uses the latest gauge revisions available at the snapshot cutoff, including provisional readings.

Mixed archives produce separate `phase49_replay` and `phase51_issued` sections. Earlier exports containing only Phase 49 retain their original report format. Re-export older snapshots that omitted the embedded Phase 51 packet. The issued comparison verifies the fit checksum, input cutoff, receipt times and probabilities. When the publisher records a missing auxiliary cache, both sides use the issued baseline and the fallback count increases.

```sh
uv run --locked python research/51-coast-aux-replay/replay.py --cache "$RADAR_CACHE"
uv run --locked python -m unittest discover -s research/51-coast-aux-replay
python3 research/51-coast-aux-replay/export_live.py --as-of 1797450300 > "$PRIVATE_SNAPSHOT"
uv run --locked python research/51-coast-aux-replay/check_live.py "$PRIVATE_SNAPSHOT" --forward
```
