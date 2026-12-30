# Five-minute rain forecasts with radar motion

**Keep the previous 50/50 blend as the server-side research reference. Use linear interpolation if only the four v6 forecasts are available.** Including the registered Combined tracker, moving fields between anchor times and retraining a dual-flow network did not establish a better rain forecast. The strongest follow-up is to test the retrained dual-flow input on new storms. Keep the tracker registry, v6, UI and alert thresholds unchanged.

[Experiment plan](PLAN.md) · [Regional and station scores](scores.csv.gz) · [Matched effects](effects.csv) · [Radar replay](ECHO.md) · [Radar training](DUAL.md) · [Field construction](FIELDS.md) · [Reproduction](REPRODUCE.md)

## Decision

The four published probabilities stay fixed. Linear averages the two surrounding five-class distributions by time. The previous 50/50 approach averages linear rain probability with one shared, three-seed rain network. The network uses the requested lead, spatial context and direct rank and mask Lucas–Kanade projections. Every new eligible candidate adds the registered Combined projection at the requested time. Combined smooths mask flow and applies a decaying growth correction. All forecasts use the four radar frames available on the same schedule. No target-time observations enter the forecasts.

We chose the lowest mean Brier score on earlier grouped calibration predictions across 96 eligible combinations. The selected method used Combined, both pure flows and two-way warping. A learned gate varied the weight of the spatial rain network relative to linear. The gate saw lead, disagreement and radar evidence. The learned dual-flow network was absent from that choice. The [plan](PLAN.md) describes the other rules and the selection procedure.

| Rule or comparison | Regional Brier ↓ | Confirmed arrivals ↓ | Regional gain vs previous |
|---|---:|---:|---:|
| Interpolate four v6 forecasts | .031234 | .038041 | −5.27% |
| Previous 50/50 blend | .029671 | .037142 | — |
| Selected inputs, spatial rain network alone | .030390 | .038580 | −2.42% |
| Selected inputs, motion correction to linear | .030360 | .037960 | −2.32% |
| Selected inputs, 50/50 | .029941 | .037275 | −0.91% |
| Selected inputs, global 75.94% network weight | .029957 | .037693 | −0.96% |
| Selected inputs, joint log-odds correction | .029787 | .037586 | −0.39% |
| **Selected inputs, adaptive gate** | **.029887** | **.037781** | **−0.73%** |
| Lowest regional score after inspection, Combined + pure flows + frozen dual, joint | .029653 | .037441 | +0.06% |
| Lowest receipt score after inspection, Combined + pure flows + warp + dense dual, 50/50 | .030004 | .036691 | −1.12% |

The previous blend improved on linear by 5.00% regionally and 2.36% on receipts. Percentages in the table instead use the previous blend as the denominator. The selected gate increased Brier by .000217, with a paired 95% interval of −.000369 to +.000834. Its confirmed-arrival error increased by 1.72%. Its unrounded score was lower at five of the nine individual leads, but no adjusted interval excluded a tie. Excluding any radar edge replication left 30,408 eligible pairs and a 1.17% disadvantage.

Only one of the 96 challengers edged ahead regionally. That retrospective difference was −.000018, with a 95% interval of −.000256 to +.000183. Its receipt error increased by 0.81%. The receipt leader improved receipt error by 1.21% but lost regionally. Neither hindsight result accounts for the search across candidates. No main candidate cleared the 2% engineering screen.

## Rain by time after issue

Brier scores average squared probability error. Lower is better. The final column is gate minus previous, with a Bonferroni-adjusted interval across the nine leads from 5,000 paired resamples. The four unchanged regional anchor scores were .027683 at issue, .025048 at +15, .032243 at +30 and .047047 at +60.

| Lead | Linear | Previous 50/50 | Selected gate | Adjusted interval for difference |
|---:|---:|---:|---:|---:|
| +5 | 0.021418 | 0.019744 | 0.021336 | -0.001065 to +0.005997 |
| +10 | 0.025671 | 0.024293 | 0.023975 | -0.001345 to +0.000389 |
| +20 | 0.031056 | 0.028769 | 0.029295 | -0.000506 to +0.001421 |
| +25 | 0.032710 | 0.030540 | 0.030524 | -0.003777 to +0.002779 |
| +35 | 0.031696 | 0.031217 | 0.032544 | -0.000262 to +0.003076 |
| +40 | 0.039619 | 0.036393 | 0.036685 | -0.001211 to +0.003302 |
| +45 | 0.034273 | 0.032372 | 0.032370 | -0.000503 to +0.000590 |
| +50 | 0.031023 | 0.030515 | 0.029742 | -0.003185 to +0.000512 |
| +55 | 0.033636 | 0.033193 | 0.032516 | -0.003258 to +0.000653 |

Mean F1 at earlier fitted thresholds was .614 for the previous blend and .606 for the gate. On confirmed arrivals these were .579 and .586. Linear scored .596 there. The gate improved regional onset error from .4129 to .4100 and continuing rain from .2834 to .2791. It worsened clearing from .1061 to .1106 and sustained dry from .00584 to .00603. Five-class ranked probability error rose from .020547 to .020609. We retained the linear distribution within wet categories. None of these secondary checks selects an alert threshold.

## What did each motion input contribute?

Negative changes mean lower rain error. Each pair holds other factors and the rule fixed. Counts describe related model variants. They are not independent trials.

| Change | Regional improvements | Mean Δ Brier | Receipt improvements | Mean Δ Brier |
|---|---:|---:|---:|---:|
| Add Combined to matched rank and mask | 4 / 6 | -0.000065 | 0 / 6 | +0.000263 |
| Add both pure flows | 24 / 36 | +0.000004 | 8 / 36 | +0.000146 |
| Add mask warp | 16 / 36 | +0.000028 | 22 / 36 | -0.000071 |
| Add frozen dual | 15 / 24 | -0.000035 | 21 / 24 | -0.000102 |
| Add dense dual | 19 / 24 | -0.000118 | 24 / 24 | -0.000314 |
| Replace frozen with dense | 18 / 24 | -0.000083 | 24 / 24 | -0.000212 |
| Mask warp vs stationary crossfade | 5 / 6 | -0.000096 | 6 / 6 | -0.000477 |
| Rank warp vs mask warp | 2 / 6 | +0.000002 | 1 / 6 | +0.000080 |

Moving the predicted fields usually beat a stationary crossfade, yet adding a warp to direct Combined projections did not reliably lower error. Retraining the dual network showed the most consistent incremental gains. It improved on the frozen input for 18 of 24 regional comparisons and all 24 receipt comparisons. It still needs to beat the simpler previous forecast on new data.

### Radar verification

The registered tracker scored .74237 on the 9×9 fractions skill score across 6,909 December radar targets. The stationary field blend scored .72039 and the mask warp .74220. At the original cutoffs, mask flow led the early times and dense dual led the later ones. At a common .50 threshold, dense dual led overall at .76574 versus mask flow at .75481. Its central echo area ratio fell from 1.534 to 1.099 while recall fell from .764 to .657. Three storms support that comparison. On the separate March sample, dense dual reduced continuous echo Brier by 1.02% vs frozen and 1.63% vs its own four-field interpolation. Better radar placement did not guarantee better rain probabilities at the gauge.

## Training-window check

All new primary fits used 4,504 training issues after the radar training cutoff. The previous blend used 5,460. Restricting the previous architecture alone increased Brier by 1.63%. We therefore repeated every rule for the nine input sets without additional dual-flow fields using all 5,460 issues. The matched control reproduced the previous network probabilities exactly. See [full-history scores](history.csv).

This exploratory run selected Combined plus mask warp with an adaptive gate using earlier calibration scores. It scored .029861 regionally, 0.64% worse than the previous blend, and .037881 on confirmed arrivals, 1.99% worse. Reusing the primary gate's inputs with all issues narrowed its regional disadvantage to 0.38%. Even the best champion-inclusive regional result after inspection, Combined plus mask flow with a fixed learned weight, improved by just 0.13% and lost 0.70% on receipts. No full-history strategy beat the previous blend on the receipt subset.

## Scope and design

- The regional predictor was evaluated at one gauge, on 3,470 later issues with 31,194 eligible forecasts, 2,919 wet pairs and 481 distinct wet targets across 11 wet groups. The 801 confirmed-arrival issues cover three wet groups. The other 2,669 assume the historical scan schedule. The centered target requires five complete gauge minutes. These storms appeared in earlier research. Results are retrospective.
- Regional calibration used 2,721 earlier issues with five grouped folds and an 87-minute purge. The published Now component had previously seen this period. Joining the same regional calendar to the [matched Coast history](../72-five-minute/COAST.md) supplied station anchors for 814 shared issues. The original sensitivity check compared the previous blend with the gate. On 244 shared calibration keys the scores were .192597 vs .195632. On the 570 shared issues with confirmed receipts the scores were .049552 vs .050757. These rows already contribute to the regional results.
- With the pictured 13:50 issue at 14:05, show Now at 14:05, then 14:20, 14:35 and 14:50. Only 14:35 needs interpolation. At this age the previous blend and selected gate both averaged .034177 across visible rows vs .034653 for linear. The receipt-only values were .040790, .040987 and .040736. At a ten-minute delay all four visible targets are intermediate. The corresponding regional errors were .031105, .030925 and .032909. These are fixed-age simulations, conditional on validity.
- For a browser-only change, derive targets from the browser clock, drop past rows, retain issuance and expiry, and select exact timestamps first. Interpolate the full distribution within one valid issue. Never extrapolate past +60. At non-five-minute times this is a display approximation. No one-minute validation was performed. On stale or missing data show the last complete unexpired issue with a warning, otherwise show unavailable. Recompute when the tab resumes. Reuse the normal refresh schedule without new radar requests.
- For a later server comparison, compute all nine additions once per issue using shared flows and batch the grid. Publish one complete version keyed by issue and model, deduplicate retries, and keep the prior valid issue on failure. Dual feature projection plus network evaluation increased by about 19 ms at 13 instead of three leads on this Mac once velocities were available. The measurement excludes end-to-end grid delivery on the Jetson. Test publication latency and storage there before any release. Preserve the existing four forecasts and alert policy.
