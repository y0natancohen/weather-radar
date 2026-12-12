# Municipal rain and radar discrepancies

Registered before computing the candidate scores on December 12, 2026. Does transporting recent municipal gauge–radar discrepancies improve the Coast forecast or a forecast at another municipal gauge?

## Arms and timing

1. Reproduce the frozen full-strength Phase 51 Coast forecast. At municipal verifiers reproduce the Phase 48 experiment 9 radar-plus-neighbor model with eligible municipal peers visible. Mask the verifying gauge and its aliases before deriving predictors. Retain complete ten-minute outcomes at +15, +30 and +60 minutes.
2. For an ordinary donor control, add the transported weighted municipal wet indicators minus the development wet frequency to the baseline log odds. The physical station, lag, wind, donors and spatial weights match the candidate.
3. For the candidate, subtract the radar-estimated chance of measurable rain at each donor in its own measured interval from its wet indicator. Add the transported weighted discrepancies to baseline log odds. Fix the coefficient at one. Calibrate the donor radar estimator on five official sites in 2025, with natural frequencies. Use the mean echo coverage of the 3 × 3 neighborhood at the two five-minute scans ending the donor interval. Use bins for zero, (0, 0.25], (0.25, 0.5], (0.5, 0.75], and (0.75, 1], with one development-frequency pseudo-observation per bin.

For each issue, take the latest native municipal ten-minute accumulation within 30–35 minutes of issue with both contemporaneous scans. Transport its midpoint to the verification midpoint using the Coast ten-minute wind at the most recent aligned ten-minute slot at least 30 minutes before issue. Wind is an approximation for cell motion. Use a Gaussian kernel with 8 km bandwidth; add one unit of weight at zero correction to shrink sparse or distant donors. An unavailable wind or donor leaves the baseline unchanged. The 12 municipal donors exclude the Coast and Kfar aliases; a municipal target cannot contribute its own rain. Historical lags approximate receipt. No observation from the target verification window enters predictors.

## Evaluation and decision

Score one frozen configuration without tuning. Use the Phase 51 November 23–December 8 matched calendar for Coast and show the municipal-overlap period of December 7–8 separately. Use the Phase 48 municipal panel of December 7–9, counting sites and leads equally. Report Brier by lead and on active weather, 30% alert counts, and input availability. Compare baseline, ordinary donor and discrepancy on identical rows. The municipal evidence spans one shared storm; adjacent leads, dates and stations do not provide an independent-storm uncertainty interval.

Keep the candidate for independent confirmation only if it beats both controls on Coast's overlap calendar and the held-out municipal panel. Otherwise retain the incumbent. A production change requires fresh storm-level evidence against Phase 51. Stop after reproducing the published baselines and scoring all arms.
