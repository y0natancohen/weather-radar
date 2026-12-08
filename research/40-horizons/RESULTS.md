# Five-class rain forecasts by lead

Keep the serving champion. Across ten candidates, the one-hour occurrence correction merits a prospective trial. It won the selection comparison at +60 and reduced confirmation RPS by 0.93%, but wet-timestamp RPS worsened on both splits. At +15 the existing locked challenger remains competitive. At +30 the strongest selection gain reversed on confirmation.

## Locked selections

Normalized RPS averages the four cumulative class-threshold Brier scores with equal weights. Lower is better. Relative skill is the percentage reduction from the same lead's serving baseline. The brackets show a paired seven-day block bootstrap 95% interval using 5,000 resamples. Storm wins count improvements on wet timestamps from 13 distinct confirmation storms.

| Lead | Choice on selection | Selection RPS, baseline → choice | Confirmation RPS, baseline → choice | Confirmation skill [95% interval] | Storm wins |
|---|---|---:|---:|---:|---:|
| +15 | Shared radar trajectory, lowest RPS | 0.032402 → 0.030311 | 0.029336 → 0.029399 | −0.21% [−2.10%, +5.27%] | 5/13 |
| +15 | Occurrence correction, lowest eligible RPS | 0.032402 → 0.031939 | 0.029336 → 0.029116 | +0.75% [−2.74%, +4.61%] | 5/13 |
| +30 | Shared radar trajectory, lowest RPS | 0.039694 → 0.037977 | 0.037642 → 0.038042 | −1.06% [−5.83%, +0.85%] | 3/13 |
| +60 | Occurrence correction, lowest RPS | 0.032769 → 0.032595 | 0.056850 → 0.056323 | +0.93% [+0.23%, +5.11%] | 9/13 |

The operational selection rule requires better overall and wet RPS, with no deterioration in dry RPS, average rain probability on dry timestamps, or the conditional very-light-versus-light Brier score. Only the serving baseline qualified at +30 and +60. At +15 the previously locked phase 37 challenger scored 0.029103 on confirmation, slightly below the new occurrence correction's 0.029116.

If a single family must serve every lead, shared radar trajectory won on mean selection RPS (0.033632 versus baseline 0.034955). Mean confirmation RPS also improved (0.040838 versus 0.041276). Its +60 gain of 3.13% outweighed its losses at +15 and +30. Each lead has equal weight in these means.

## What changed on rainy and dry timestamps?

- At +15 and +30, shared radar trajectory improved dry RPS but worsened wet RPS on both splits. On confirmation, +30 dry RPS fell from 0.000562 to 0.000534, while wet RPS rose from 0.577503 to 0.584140.
- At +60, the occurrence correction reduced confirmation dry RPS from 0.005866 to 0.005186 and mean rain probability on active dry cases from 3.33% to 3.25%. Wet RPS rose from 0.644485 to 0.645738 despite improvement in nine storms. Storm wins count each storm equally, while wet RPS counts every wet timestamp equally.
- On gauge-classified mixed days, +60 occurrence RPS fell from 0.045749 to 0.045306. On dry days, mean predicted rain probability moved from 0.713% to 0.717%. Neither model crossed the 10% rain alert threshold on any matched dry-day issue at this lead.
- The specialized +60 radar trajectory scored 0.052485 on confirmation, the lowest observed at that lead. It had lost on selection (0.033825 versus 0.032769). This retrospective result supplies a candidate for a fresh comparison.

## Data and interpretation

Each forecast uses an assumed ten-minute radar age. Gauge inputs cover the hour ending twenty minutes before issue. Training begins December 2023. Selection runs from January 1 through March 28, 2026. Confirmation runs from April 1 through December 8, 2026, subject to available data. Each split contains its own storms. This later calendar has been reviewed in earlier phases, so prospective testing remains necessary.

| Lead | Selection active wet / sampled dry | Confirmation active wet / sampled dry |
|---|---:|---:|
| +15 | 198 / 59 | 211 / 68 |
| +30 | 199 / 48 | 211 / 48 |
| +60 | 194 / 54 | 211 / 38 |

Each wet observation carries weight 1 and each sampled dry control carries weight 64. Historical radar backfill requested all leads for wet targets and specifically requested the +15 origin for sampled dry targets. Some calendar blocks also have systematic radar requests. At longer leads a dry target can be missing its radar origin. The dry weights account for the original sampling fraction and leave this additional coverage difference unresolved. Compare candidates on identical cases within each lead. For the next decision, evaluate a continuously collected calendar or fill the missing radar origins for sampled controls across all leads. Confirm receipt times on prospective forecasts.

The machine-readable score file includes all ten candidates, Brier scores by threshold, common-issue diagnostics, dry-day alert rates, and storm details. The lock file records the selection choices and fitted coefficients.
