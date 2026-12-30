# Rain forecasting findings and decision history

**Historical study.** The original 3,465 tests per lead predate the completed receipt windows and radar recovery in #57. The [release handoff](../70-dual-hour/COMPLETION.md#what-the-evidence-says) records the 3,555 / 3,555 / 3,556 paired comparisons, recovered wet case, receipt regressions and cutoff parity fix. Use the [release checklist](../70-dual-hour/COMPLETION.md#release-checklist) for current operations.

Updated 18 December 2026. Start with the [release plan](PROMOTION.md) for execution, [paired scores](README.md) for measurements and [decision ledger](../../experiments_log/DECISIONS.md) for earlier experiments.

## Which baseline applies?

The transition experiments ran against `b1c6418` (PR #51). The merged reference at planning time is `1c6a021` (PR #53). Both use the Phase 64 regional probabilities. PR #52 changed the matched station path at +60. PR #53 also changed +30. Distinguish [66-evolution](../66-evolution/README.md) from [66-coast-transfer](../66-coast-transfer/README.md). Record the running revision separately before any cutover. The two research branches independently used the number 65. Refer to [65-transitions](../65-transitions/PROTOCOL.md) and [65-coast60](../65-coast60/README.md) by directory.

| Request | Current source on main | Consequence for the next evaluation |
|---|---|---|
| Now, all covered locations | [Phase 59](../59-local/README.md) smoothed radar | Preserve the probability, intensity and decision threshold. |
| Regional cells, including Coast without an issue match | [Phase 64](../64-regional/README.md) | Test each future lead separately. The gauge measures performance at one point. |
| Matched Coast +15 | [Motion-corrected Coast](../coast-transfer/README.md) with existing intensity shares | Regional improvements do not directly change these matched forecasts. |
| Matched Coast +30 | [v4 blend](../66-coast-transfer/README.md), 43.068643150024627% regional | Keep the original regional probability at the matched pixel. |
| Matched Coast +60 | [Full distribution blend](../65-coast60/README.md), 26.42137976492278% regional | Any change to regional +60 can change the served station forecast. Compare the complete mixture against v3. |

## What has survived repeated tests?

1. **Project echoes through the full lead.** [Phase 62](../62-radar-tracking/RESULTS.md) found that backtracking beat repeating the latest image. With the normal ten-minute scan lag, the actual projection spans 25, 40 and 70 minutes. A nearby cell can move away from the point. More weight on current rain can also increase errors during clearing.
2. **Separate spatial skill from point probability.** [Phase 63](../63-learned-radar/RAIN.md) found that refitting the rain mapping explained much of the gain. [Phase 64](../64-regional/README.md) selected a regional refit at +15, combined flow at +30 and neural coverage with rank flow at +60. This reduced regional mean Brier from .048762 to .035763. The [standalone benchmark](../62-radar-tracking/TRACKING.md) scores spatial fractions with no gauge inputs. A win on one task cannot promote the other.
3. **Include different transitions and report who pays for the gain.** [65-transitions](../65-transitions/NEURAL.md) tested neural and statistical forecasts. The +15 blend improved onset Brier and lost precision. At +30 the conditional forecast improved clearing Brier but its weighted recall fell from .8466 to .6986. At the validation cutoff it detected 133 of 188 starts versus 155. Fitting the final cutoff on all eligible predictions is a separate step.
4. **Track the predicted area as well as its direction.** [Phase 66](../66-evolution/README.md) trained a local area network from 1,580,640 samples. The selected tracker scored .68811 on selection. Mean FSS against combined went from .36055 to .35823 in March and .71962 to .74541 on December receipts. Its +60 central forecast area was 35% of observed in March and 165% in December. Area plus rank detail was a useful secondary comparator. March had two fully supported storms and 90.08% defined draws. Neither met the independent promotion requirements.
5. **Count availability separately from forecast quality.** [Phase 67](../67-latency/README.md) reconstructed 537 of 566 scheduled issues from December 15 at 06:00 UTC using four scans ending 10–25 minutes earlier, versus 276 at the usual age. Of 261 additional issues, 256 / 254 / 252 had complete targets. Correcting scan age lowered mean Brier from .117972 to .105543 against ignoring that delay. In the only 39 comparisons with identical target times, the earlier forecast proxy won .126242 to .135880. The archive cannot tell us what appeared on a phone.
6. **Treat new weather inputs as a separate experiment.** In that same receipt-time check, the age-adjusted radar mean was .088700, the full age and weather correction .111985, and surface conditions plus METAR .091110. Surface inputs improved F1 at each lead and cut +60 false alarms from 164 to 139 at unchanged hits. Only 20–23 wet training cases were available per lead. Keep the current probability and alert contract. The [location studies](../location/CALIBRATION.md) also found that retrospective gains could reverse when enforcing actual receipt times.
7. **Keep the station comparison current.** PR #52 reduced matched +60 Brier from .152167 to .150456 on the 561 issues used to fit the blend. Within the same Coast history, 569 issues had qualifying scan receipts in the December 12–17 replay. Brier fell from .065779 to .063225 there. From December 15 at 06:00 UTC, onset Brier worsened from .28050 to .31662. The 569 pairs include eight windows recovered from additional verified minute readings. They must stay distinct from the regional and delayed samples.

## What the next release would change

[Phase 68](README.md) selected the +15 neural blend, +30 conditional forecast and +60 conditional/tracker mixture on validation. The following estimates are computed from [the per-lead results](results.json). The proposed release retains the incumbent at +60 after the mixture lost on replay. This is a **post-replay calculation**, pending verification using exported serving code.

| Regional sample | Current mean Brier | All validation choices | Proposed +15/+30 with current +60 |
|---|---:|---:|---:|
| Pooled weighted | .035763 | .035168 | .035088 |
| Confirmed receipts only | .040107 | .040565 | .040700 |
| Regional fallback at Coast on v2-centered keys | .130804 | .126850 | .126442 |

Average the three lead scores equally. The proposed change implies a 1.89% pooled improvement and a 1.48% receipt-only regression. There were only 8–9 verified wet storms in the pooled comparison and 2–3 in the receipt subset. The individual paired 95% intervals span zero. The +30 result reverses without sampling weights. The fallback sample shares 244 issues with the pooled sample. The [second site](secondary.json) has 22 distinct targets, all wet. Never pool these populations or describe these results as citywide accuracy.

**Original near-zero forecasts.** Of 326 issues with measured rain around issue time, the incumbent predicted under 1% rain 14 times at +15 and 16 at +30. Three at each lead verified wet. The selected forecasts did so three times at each lead, all dry. These are retrospective, unweighted counts. A centered current observation uses two later minutes, so it can label the analysis only. The experiment cannot attribute the original screenshot to a bug or determine its outcome.

**Separate +60 hypothesis.** The neural model alone lowered pooled Brier .047974 → .047047 and improved F1 .4020 → .4304. Recall fell .6079 → .4988. In the [December transfer](delayed.json), Brier improved .106453 → .096581 on 268 on-time pairs and worsened .136548 → .137327 on 252 late pairs. Omitting one date reversed the on-time gain. This candidate emerged after inspecting the replay. Keep the selection history visible and compare it with the actual v4 blend before any promotion.

## Matched Coast after PR #53

The approved +30 blend scored .050341 against .053167 for v3 on 626 complete targets. The [supplement](../66-coast-transfer/README.md#release-decision) added 57 complete dry outcomes and ten incomplete windows. The calibrated cutoff is .45215309234592205. The change helped clearing but worsened continuing-rain Brier on the original receipts.

The archived comparisons used fixed v4 weights. The fit diagnostic uses the November 26–December 6 keys that set those weights. The receipt diagnostic requires a timely radar quartet in the December 12–17 issue log. Join by issue and use the same five-minute observations. The original arrays lack the supplemental 67 issues, so these are paired diagnostics only. Each entry shows v4 → candidate.

| Replace the regional input | Fit diagnostic, 561 issues | Timely radar, 569 issues |
|---|---|---|
| Conditional +30 | .113459 → .113816 | .055354 → .055919 |
| Neural +60 | .150456 → .150171 | .063225 → .062881 |

Protect the matched +30 input even if the new regional forecast wins. The neural +60 hypothesis warrants the separate promotion replay. The regional table above excludes the matched station.
