# Five-minute rain estimates between the v6 forecasts

**For the existing four-value API, use linear interpolation. For a server-side upgrade, average linear interpolation with one shared motion model.** The 50/50 blend reduced regional Brier error at every new lead and by 5.00% on average. A single fitted weight did slightly better overall. The difference between the two blends was small and uncertain. Neither approach requires nine independently served models. Keep the current four predictions unchanged. This offline study changes no alert thresholds, serving models or UI.

[Study protocol](PROTOCOL.md) · [Reproduction](REPRODUCE.md) · [Regional data](REGIONAL.md) · [Matched station](COAST.md) · [Neural networks](SPATIAL.md) · [Regional scores](regional.json) · [Coast scores](coast.json) · [Transfer](transfer.json)

## Evidence

We used the same four input scans for each regional forecast. Dedicated models trained on 5,460 pre-2026 issues. We used 2,721 later issues for model choices, blend weights and alert thresholds. We reserved 3,470 October–December issues for scoring. Earlier v6 research has already examined some of these storms. The comparison tests the regional grid at the Coast gauge. It cannot establish skill across the grid.

We required all five measured minutes centered on each target. Missing labels excluded 36 of 31,230 test pairs from all methods. The remaining 31,194 pairs contain 2,919 wet cases but only 481 distinct wet target times. Each lead uses its original historical sampling weights. Each receipt has weight one. The headline number is the mean of the nine lead scores. Lower Brier error indicates better rain probabilities. A 5% reduction in Brier error does not mean five percentage points more correct forecasts.

| Forecast strategy | Regional Brier | Confirmed receipts | Five-class RPS | Alert F1 |
|---|---:|---:|---:|---:|
| Earlier endpoint | .034850 | .044313 | — | .580 |
| Nearest endpoint | .032088 | .039712 | .021714 | .617 |
| Linear interpolation | .031234 | .038041 | .021226 | .607 |
| Shape-preserving cubic | .031093 | .038801 | — | .620 |
| Fitted two-endpoint weights | .031334 | .038132 | .021286 | .613 |
| Four-anchor regression | .031973 | .038265 | — | .609 |
| Dedicated model chosen per lead | .030686 | .038506 | — | .603 |
| Dedicated choice blended with linear | .030307 | .037780 | .020740 | .599 |
| Shared network with motion | .030062 | .038567 | .020615 | .625 |
| Shared network, nine fitted weights * | .029669 | .037499 | .020535 | .615 |
| Shared network, one fitted weight * | **.029584** | .037298 | **.020492** | .626 |
| Shared network, fixed 50/50 * | .029671 | **.037142** | .020547 | .614 |

An asterisk marks an exploratory follow-up after inspecting the first run. We fit weights only on earlier data. We tested these variants on the same storms. The fitted shared weight assigns 63.5% to the motion forecast. All blends and the single network use the interpolated conditional wet-class mix to distribute their predicted rain probability. RPS measures mean squared error across four cumulative class probabilities. F1 uses separate earlier-data cutoffs and never ranks models. The complete tables include dry and wet transitions, log loss, bias, unweighted error, precision, recall, validation scores and all methods.

## Which times benefit?

The last columns report the lowest observed error for each lead. These are descriptive. Choosing a production model at every timestamp using these test minima would overstate the benefit.

| Lead | Wet / eligible | Linear | 50/50 | Relative gain | Lowest observed | Method |
|---:|---:|---:|---:|---:|---:|---|
| +5 | 346 / 3,467 | .021418 | .019744 | 7.8% | .018558 | Spatial context |
| +10 | 349 / 3,466 | .025671 | .024293 | 5.4% | .024134 | Shared weight |
| +20 | 334 / 3,465 | .031056 | .028769 | 7.4% | .027953 | Motion network |
| +25 | 340 / 3,465 | .032710 | .030540 | 6.6% | .029475 | Spatial context |
| +35 | 322 / 3,465 | .031696 | .031217 | 1.5% | .031105 | Dedicated choice blended with linear |
| +40 | 305 / 3,466 | .039619 | .036393 | 8.1% | .035079 | Motion network |
| +45 | 296 / 3,467 | .034273 | .032372 | 5.5% | .032243 | Shared weight |
| +50 | 302 / 3,467 | .031023 | .030515 | 1.6% | .030515 | Fixed 50/50 |
| +55 | 325 / 3,466 | .033636 | .033193 | 1.3% | .033193 | Fixed 50/50 |

The original verification scores are .027683 at issue, .025048 at +15, .032243 at +30 and .047047 at +60. The study leaves these values alone. The apparent dips and peaks across time can reflect changes in which storm moments enter a given lead. Compare methods within a row.

## How stable are the gains?

We resampled 71 issue groups 5,000 times, retaining all leads from the same issue together. Only 11 groups contained a wet intermediate target. Negative differences favor the challenger. The intervals do not correct for earlier research, exploratory model choice or geographic transfer.

- **Primary test.** Selecting a dedicated model per lead on validation improved mean error by 1.75%. The paired difference was −.000548 with 95% interval [−.001418, +.000277]. All nine intervals for this comparison included zero after adjustment for nine leads. The primary comparison did not clear the simplicity screen.
- **Planned blend.** Mixing those choices with linear improved the mean by 2.97%. The interval [−.001813, −.000048] excludes zero. Every wet-group omission kept the gain. Confirmed receipts improved 0.69%. This secondary strategy met the design screen but required four different model families.
- **Simpler follow-up.** The fixed 50/50 difference was −.001563 [−.002751, −.000192]. Its smallest gain after omitting one wet group was .001017. Among 3,459 issues complete at all leads, scores were .031268 for linear and .029704 for 50/50. The fitted weight minus 50/50 difference was just −.000087 [−.000220, +.000057]. These exploratory results need independent confirmation.
- **Confirmed arrivals.** Among 801 issues with known scan receipts, 50/50 improved average error by 2.36%. The paired interval [−.002123, +.000634] includes zero. It lost at +20 and +45 on this subset. Only three wet groups qualify. The standalone motion network lost 1.38% here despite its strong overall result.
- **Rain transitions.** Against linear, 50/50 reduced error at onset from .460899 to .412924, continuing rain from .297129 to .283375 and clearing from .108777 to .106105. Dry-to-dry error rose from .005147 to .005840. These are retrospective subgroups. The model never sees the gauge's current state during inference.

## Station and production checks

The [matched station replay](COAST.md) used 1,217 Coast issues. The v2-centered keys set the calibration parameters. Among 656 issues with qualifying radar receipts, linear had the lowest Brier among the eight four-anchor methods at .044565. Fitting endpoint weights gave .044568. One storm accounts for 393 of 498 wet pairs. The [exploratory transfer check](transfer72.py) intersected the matched and regional test schedules and held the network fixed. On those 570 matched issues, averaging the station interpolation with the regional motion forecast reduced error from .051214 to .049552 (3.25%). Those observations already enter the regional and station diagnostics. Count each issue once.

The v6 publication check covers December 19–28 UTC through the extraction timestamp in coast.json. Of 2,741 elapsed slots, 2,141 forecasts were archived, including 60 without a matched station forecast. We excluded 379 matched +5 predictions published at or after the first minute of the target window. A target becomes final at the second UTC midnight following the end of its window. Use the latest eligible revision then. The finalized targets were all dry and only two distinct provisional wet targets qualified. This check measures recent coverage and dry-weather behavior. It cannot decide the wet-weather comparison.

## Implications for the phone

- The browser can interpolate the complete five-class distributions from the current response. Work from one immutable issue. A direct target wins on an exact match. Respect expiry and never extend coverage beyond the last target. An interpolated value has no fitted alert threshold.
- For the stronger option, compute the shared network once across the nine intermediate leads at publication. The same four radar scans supply both motion fields. No extra provider calls are necessary. Average its wet probability with linear, retain relative wet shares and keep original anchors. The shared network is an ensemble of three small fits. Full-grid runtime and storage on the Jetson remain unmeasured.
- At 14:05 with a 13:50 issue, the targets for a 15-minute display are +15, +30, +45 and +60. Only +45 needs a new probability. At this fixed age, the mean across visible rows improved from .034653 to .034177 with 50/50. At a ten-minute delay, all four visible times are intermediate. Mean error improved from .032909 to .031105. These are fixed-age simulations, conditional on the issue being valid.
- Five-minute scoring supports five-minute centers. The browser can show the current clock alongside the nearest centered window. Mark interpolation between centers explicitly if displaying an exact minute. This study has no one-minute accuracy estimate and supplies no forecast beyond issue +60.
