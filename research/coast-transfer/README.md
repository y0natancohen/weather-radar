# What transfers from Now to +15?

**December 17 decision.** Retain the [Phase 59 regional Now model](../59-local/README.md). Its Brier score on the same 561 Coast issues was 0.108800, lower than the smoothed Phase 57 score of 0.117599. This comparison covers one site. It does not measure regional accuracy or test smoothing Phase 59.

Advance the hybrid to [Coast promotion review](../coast-benchmark/DECISIONS.md). Its equal-lead Brier score fell 1.22% relative to Phase 51. The simpler fixed correction improved both wet and dry error. Both rules reuse the existing radar sequence and Phase 51 probability. This study changes no serving code, benchmark, target or champion.

## Why the apparent gain shrank

The phone shows the regional radar grid. The API also carries a separate, stronger binary forecast for the Coast gauge. The current Now fit adds the mean unprojected radar rank in a 3 × 3 neighborhood at issue minus 10 and 15 minutes. The hybrid keeps the original projection-only Phase 57 mapping for its +30 and +60 corrections. At the time of the archive audit the publisher still ran the earlier Now formula. Phase 58 is a research extension for later leads. The [flow audit](FLOW.md) traces the paths and station inputs.

I reconstructed four scans per issue using the 561 v2-centered keys in the [Coast history](../coast-history/README.md). They cover nine UTC dates from November 26 to December 6. The latest scan ends ten minutes before issue. Each forecast uses the same location and complete five-minute gauge total centered on its target. [The comparison](comparison.json) includes every eligible issue, with equal weights. Scores are binary Brier error, lower is better. Now has 142 wet windows. The future leads have 137, 148 and 151. Only the future leads count toward the official mean.

| Forecast at Coast | Now | +15 | +30 | +60 |
|---|---:|---:|---:|---:|
| Old phone grid | 0.168610 | 0.159027 | 0.197451 | 0.222173 |
| Refit on five-minute totals with coverage alone | 0.119735 | 0.105824 | 0.134771 | 0.188388 |
| Coverage, rank and persistence | 0.120407 | 0.107293 | 0.127988 | 0.188121 |
| Regional Phase 59 with local ranks | **0.108800** | — | — | — |
| Add the Now features at each future lead | — | 0.108505 | 0.128814 | 0.181264 |
| Average nearby Phase 57 / selected 58 probabilities | 0.117599 | 0.101846 | 0.129709 | 0.169102 |
| Phase 43 radar and gauge | — | 0.097292 | 0.125842 | 0.169917 |
| Phase 47 gauge fusion | — | 0.094206 | 0.121333 | 0.162490 |
| Phase 49 learned blend | — | 0.093396 | 0.118736 | 0.158587 |
| Phase 51 with weather correction | — | 0.094463 | 0.118488 | 0.153021 |

**The refit transferred.** Against the old grid the full radar model lowered error 28.6% at Now and 31.8% at +15. Fitting a new coverage curve alone accounted for the entire gain on these dates. The refit changed the target, calibration and training procedure together. It cannot isolate the effect of the label window. Phase 58 already included the Now features at +15 and +60. Its earlier selection kept only coverage at +30. The [broader weighted grid study](../58-future/README.md) found a further +15 benefit from the added features. These nine dates use a different sampling distribution.

**The baseline matters.** The full radar model still had 14.9% more +15 error than Phase 51. Phase 51 itself lost to Phase 49 at +15 here but gained at +60. The [direct feature experiment](TRANSFER.md) kept Phase 51 and added projected and Now rank and persistence contrasts. Error rose from 0.121991 to 0.122146. Removing the rank terms with other coefficients fixed gave 0.121941. On broad weak echoes the adjustment often cut the probability. For the diagnostic subset with projected rank divided by five minus coverage below −0.20, the actual wet rate rose from 37.5% on training rows to 67.3% in evaluation. Phase 51 predicted 51.2% and 62.8% respectively.

**Extra projection time alone fails to explain +15.** Match each early forecast to a later issue at exactly its target. Apply the same Phase 57 mapping twice, first to the long projection, then to the later ten-minute projection. Both verify against the identical five gauge readings. At +15 the older projection actually scored better on these pairs. New radar helped substantially at longer leads. The later estimate serves only as a diagnostic. It never enters the early forecast.

| Lead | Matched targets | Earlier projection | Later Now |
|---|---:|---:|---:|
| +15 | 438 | 0.118332 | 0.125093 |
| +30 | 351 | 0.158639 | 0.131825 |
| +60 | 323 | 0.203173 | 0.132819 |

## What worked

Averaging within a 25 × 25 projected patch reduced radar-only error at all four horizons. Widths of 1, 2.5, 4 and 7 pixels allow for increasing position uncertainty. [Motion controls](MOTION.md) include a signed timing shift, which lost at every lead. [Blend controls](GRID.md) include training-fitted radar weights, which overemphasized radar on these dates.

- **Fixed correction.** Apply Phase 57 to the projected patch. Add the Gaussian mean wet probability minus the central probability to Phase 51 log odds. A flat patch leaves the forecast unchanged.
- **Hybrid.** At +15 use 75% Phase 51 and 25% Gaussian-averaged Phase 58 probabilities. At +30 and +60 use the fixed correction. The +15 score moved from 0.094463 to 0.092821 with a center-only blend and then to 0.092026 with averaging. About one third of that gain came from averaging at the same weight.

| Future rule | +15 | +30 | +60 | Mean | Wet detections / 436 | False alarms / 1,247 |
|---|---:|---:|---:|---:|---:|---:|
| Phase 51 | 0.094463 | 0.118488 | 0.153021 | 0.121991 | 236 | 84 |
| Fixed correction | 0.094173 | 0.117313 | 0.152176 | 0.121221 | 237 | 79 |
| Hybrid | 0.092026 | 0.117313 | 0.152176 | **0.120505** | 232 | 74 |

All detection and false alarm counts here and in the archived study outputs use a historical diagnostic cutoff of strictly above 50%. Release signals use the selected model’s own per-lead F1 thresholds with an inclusive comparison. At the diagnostic cutoff, the hybrid saved ten false alarms and lost four detections. The paired 95% interval for the change in mean Brier was −0.003267 to +0.000429. The fixed correction interval was −0.001207 to −0.000335. Both comparisons reuse the same nine dates. The hybrid was a follow-up after inspecting the equal-weight blend. Intervals resample issue dates and ignore multiple comparisons. Scores can change on a new storm.

### Rain starting and ending

Group by what the gauge measured at issue and at +15. These are endpoint labels, so a shower could have stopped and restarted between them. Neither label was an input. The hybrid improved both dry outcomes and hurt both wet outcomes. Across all three leads, its wet-only error increased in each of four observed storm groups. The fixed correction lowered wet error in three, including a near tie in the smallest group of three pairs. Storm boundaries follow Phase 58, with a gap in the gauge or more than six hours between tips.

| Now → +15 | Cases | Phase 51 | Fixed | Hybrid |
|---|---:|---:|---:|---:|
| Dry → wet | 53 | 0.311482 | 0.311063 | 0.353125 |
| Wet → dry | 58 | 0.212775 | 0.212822 | 0.182298 |
| Wet → wet | 84 | 0.157107 | 0.155580 | 0.168478 |
| Dry → dry | 366 | 0.029911 | 0.029869 | 0.022365 |

### Three forecasts in UTC

- December 3 at 04:15. The gauge was dry, then recorded 0.1 mm at +15 and 1.0 mm at +30. Phase 51 gave 57.8% at +15. The radar neighborhood gave 23.8%, pulling the hybrid down to 49.3% and turning a detection into a miss. The fixed rule held at 58.1%.
- December 3 at 05:30. The gauge stayed dry. A strong echo raised the direct rank adjustment from 73.8% to 78.1%. The fixed correction lowered it to 71.0% and the hybrid to 63.9%. Both reduced the probability error but still triggered a false alarm.
- December 6 at 18:30. Phase 57 estimated 0.5% rain and the gauge was dry. Fifteen minutes later the gauge recorded 0.9 mm. A strong approaching echo helped the direct rank correction, raising 70.5% to 75.0%. The hybrid reduced it to 62.6%. A low Now probability can coexist with a high short-term forecast.

## What the December 12–14 availability check showed

[The replay](live.json) uses the issue log from December 12–14 UTC, including one wet event on December 14. Its availability check covers every eligible Phase 51 issue, including forecasts that lacked four timely radar scans. The reference is the recorded Phase 51 forecast, verified from its saved packet. Candidates are simulations. The export froze December 16 at 19:45 UTC. Each gauge day freezes at the end of the following UTC day. Forecasts must have been archived more than five minutes before the future target. Of 598 archived issues, 595 had at least one eligible target, giving 1,773 pairs with 68 wet outcomes. We score each lead separately before taking the mean.

| Rule over the same 1,773 pairs | +15 | +30 | +60 | Mean | Detections | False alarms |
|---|---:|---:|---:|---:|---:|---:|
| Issued Phase 51 | 0.029632 | 0.031734 | 0.038333 | 0.033233 | 10 | 18 |
| Fixed, strict scan schedule | 0.029629 | 0.031561 | 0.038240 | 0.033143 | 10 | 18 |
| Hybrid, strict scan schedule | 0.029598 | 0.031561 | 0.038240 | 0.033133 | 10 | 18 |
| Hybrid, allow older sequences | 0.028800 | 0.031524 | 0.037990 | 0.032771 | 9 | 18 |

**Receipt times matter.** Only 267 issues had all four expected tiles in the source ledger by issue time. The newest expected tile arrived late on 237 issues, with a median delay of 266 seconds, and was absent on 15. Older tiles could also be late. This measures ledger availability. Production could fetch scans directly. The original base forecast and the extra correction have different acquisition paths.

The strict rule uses only those 267 issues for corrections, retaining the issued forecast everywhere else. A follow-up takes the most recent complete sequence received by issue. If the latest scan is 15, 20 or 25 minutes old, project the extra 5, 10 or 15 minutes to keep the target fixed. That recovered 154, 89 and 42 issues respectively, leaving 43 unchanged. It gained 1.39% across all pairs versus 0.30% for strict fallback. The calibration and spatial widths remained fixed. Report the age groups separately when replaying the full decision archive.

**Receipt log example, December 14 at 04:00 UTC.** The ledger received the 03:50 tile at 04:00:28. The production forecast appeared in the archive at 04:03:03. Both simulations exclude the 03:50 tile, even though it arrived before archival. The strict rule left Phase 51 at 7.9% for 04:15. The older sequence used 03:30 through 03:45, all received by 03:52:26. It projected 30 minutes from the last scan, yielding a neighborhood probability of 34.2% and a hybrid of 14.5%. The gauge stayed dry. This is a case where recovering a prediction increased error.

**Now went the other way on this event.** On 266 matched issues with timely scans and an archived grid, only nine windows were wet. The old grid scored 0.021526 versus 0.024768 for Phase 57 and 0.024617 after averaging. Phase 57 found six wet windows versus three and raised false alarms from three to five. These are retrospective Now estimates. Of the matched future grid probabilities, 34 differed from reconstruction by more than 0.000001, with a maximum discrepancy of 0.000460. The Coast benchmark reference reproduced within 1e−12.

## Next check

The December 12–14 study ends before the decision check starting December 15 at 06:00 UTC. It cannot provide release cutoffs. Replay the exact candidate on the [December 12–17 Coast issues](../coast-benchmark/decisions-20261217/coast.json) and use their gauge minutes. Bind the candidate archive to the scored CSV digest. Preserve the earlier-fit diagnostic, then refit F1 cutoffs on all eligible out-of-training predictions. Keep probability values unchanged.

Score the full schedule with Phase 51 fallback and retain separate age groups. Record scan observation and receipt, publication time, station ages, empty subsets and the reason for each fallback. Reuse the publisher's frames without waiting for an extra fetch. Keep missing sequences distinct from clear radar. Report the overall paired score, detections and false alarms, including dry-to-wet transitions. Separately test Kfar with real age and receipt-time masking. The [delay intervention](FLOW.md) rules out the simulated Kfar delay as an explanation for the +15 loss here.

## Reproduction

Use the verified v2-centered benchmark directory for DATASET. The training split has 1,333 issues and 3,999 forecast rows. Panel construction checks the central radar projections and all incumbent probabilities. The blend script exports the hybrid to the official scorer. The December 17 rebuild reproduced all original hybrid CSV bytes (SHA-256 `a50f440c6becda023e06d9c5c9b5326ac994460966e68dd4eccfd7fffcdb97c2`). The private ledger and radar images stay outside Git.

```sh
S=research/coast-transfer
OUT=$(mktemp -d)
PANEL="$OUT/panel.npz"
uv run --locked python "$S/panel59.py" "$DATASET" "$PANEL"
uv run --locked python "$S/transfer.py" --dataset "$DATASET" --panel "$PANEL" --predictions "$OUT/direct.csv" > "$OUT/transfer.json"
uv run --locked python "$S/motion.py" "$DATASET" "$PANEL" "$OUT/motion.csv"
uv run --locked python "$S/gridblur.py" "$DATASET" "$PANEL" "$OUT/hybrid.csv"
uv run --locked python "$S/compare59.py" "$PANEL" > "$OUT/comparison.json"
uv run --locked python -m unittest discover -s "$S"
```

For the historical December 12–14 replay, run [export59.py](export59.py) read-only on the ledger host and redirect stdout to a private gzip file. Run `uv run --locked python research/coast-transfer/live59.py "$PRIVATE_GZIP"` locally. The [source audit](FLOW.md) uses a separate, longer archive for input counts.
