# Does the previous forecast help at the same target minute?

**Keep fresh calibrated growth at +15 for Tel Aviv Coast.** Combining the current forecast with an older forecast for exactly the same minute made the 788-case selection score worse. At +5 the sign was more promising, but the available January/March test had only ten wet targets on three dates.

| Forecast | Revision tested | Result against fresh growth |
|---|---|---:|
| +15 | Include the +30 prediction issued 15 minutes earlier | 6.75% higher fixed-selection Brier error (95% interval for the increase 0.24%–21.34%) |
| +10 | Use the previous issue's +15 prediction | Winter development selected zero weight on the older forecast |
| +5 | For differences over five percentage points, give 35.5% weight to the previous +15 prediction issued ten minutes earlier | 1.11% lower Brier in the January/March replay (95% interval −8.02% to +26.20% relative skill) |

**+15 fitting and archive repair.** We compared fresh-only predictions, a global average, direction-dependent blending and extrapolating revisions. The development winner retained 76.6% of the previous forecast after a downward revision. On January 12 at 21:40, this pushed the probability for a dry minute from 11.0% back to 33.6%. It also helped some wet minutes. The dry-minute penalty outweighed the benefit.

The original cache had an older forecast for 615/788 selection origins, including every wet target. We held the fitted model fixed and retrieved 166 more older sequences. Coverage became 781/788. The remaining seven use fresh predictions. The comparison moved from 6.60% higher Brier error to 6.75% higher. The final blend scored 0.011145, against growth at 0.010440 and calibrated live radar at 0.010791. The supplemental replay measures the practical impact of a cache whose missing records were disproportionately dry. [Locked blend](revision-lock.json) · [Initial scores](revision-scores.json) · [Coverage repair](filled-selection.json)

**+5 verification.** Large revisions sometimes indicated a misplaced echo. At 15:30 on March 14 the fresh probability was 49.8% and the blend reduced it to 32.5% for a dry target. At 08:35 on January 29 the target was wet, and the same rule reduced 34.2% to 24.7%. Across 6,265 supported origins the pooled comparison gave +1.11% skill against fresh growth and +2.55% against calibrated live radar. Forecasts kept the fresh probability at 178 origins without the older input. These January/March weather dates were previously studied, and the two-day block interval includes meaningful improvement and degradation. [Short-lead results](short-scores.json)

**Update size and decisions.** Comparing +15 predictions with +10 predictions issued five minutes later for the same target, 31 winter forecasts crossed 30% upward (eight wet), and 14 crossed downward (all dry). The January panel had two downward crossings (one wet), and March had one (dry). There were 81 winter changes of at least ten percentage points among 14,332 pairs. These counts explain the effect of a possible decision threshold; the forecast and primary evaluation remain probabilistic. [Threshold and Brier diagnostics](update-audit.json)

**Live observations.** Two forecasts for 03:00 local moved from 55.2% at +15 to 59.5% at +10. The station recorded zero in that target minute, and 0.1 mm at both 02:59 and 03:02. A 53.2% forecast for 03:05 also verified dry. At 03:51 ten forecast versions had verified against eight unique target minutes, including one wet minute. The 03:20 target was dry for both issues predicting it. Five of six prospective issues produced forecasts. [Live timeline with gauge readings](field.html) · [Matched target counts](field.json)

**Follow-up on the +5 blend.** Keeping the winter fit frozen, the original February and November panels both lost against fresh growth. The pooled change was −0.49% skill (−2.18% to +0.44%), although the blend beat calibrated live radar by 6.26%. Prior images existed for all 175 wet targets and 497 of 788 dry targets. All 963 targets remained in scoring, with a fresh forecast when prior data were missing. [Seasonal transfer](short-transfer.json)

The method is an adaptation of lagged average forecasting. Hoffman and Kalnay aligned forecasts from different issue times to a common verification time and studied how to weight them in an idealized dynamical model. Our experiments test a narrower question about one-minute measured rainfall using successive radar scans. [Hoffman and Kalnay, 1983](https://onlinelibrary.wiley.com/doi/abs/10.1111/j.1600-0870.1983.tb00189.x)

## February dense replay

All 3,028 previously unresolved radar files were classified: 2,486 usable, 526 unsupported and 16 missing. The original five-minute clock contains 8,047 eligible +15 target minutes. Four valid inputs were available for 6,374 (79.2%). The station recorded 27 wet target minutes; 26 had usable radar on three dates. The 334 original weighted examples already included those same 26. All 6,040 additional paired examples were dry, so they refine the false-alarm estimate while adding no wet targets.

| Frozen model | Paired skill vs fresh growth | 95% two-day block interval |
|---|---:|---:|
| Weather-block correction, +15 | +1.11% | +0.84% to +4.35% |
| Radar-spread correction, +15 | +0.52% | +0.23% to +6.70% |
| Large-revision blend, +5 | −0.07% | −13.65% to +1.80% |

The weather-block Brier was 0.002979 versus growth at 0.003012. Its skill against calibrated live radar was +3.76%, with an interval spanning zero. With a common climatology fallback for unavailable scans, the gain against growth was +1.04% across all 8,047 issues. On the 6,040 additional dry minutes its Brier was 0.000494, versus 0.000500 for growth. Before completing the archive, the local-only replay on 1,839 additional dry minutes had the opposite ranking. These comparisons quantify the effect of incomplete cache coverage on the dry-minute estimate. This is a fuller replay of familiar storms. [Complete census and intervals](february.json) · [Frozen spread model](feb-spread.json) · [Frozen +5 model](feb-short.json) · [Local-only comparison](census-local.json)
