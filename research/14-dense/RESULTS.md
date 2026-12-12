# Dense gauge-minute verification and weather-block training

## Fifteen-minute model

Calibrated radar growth remains the research champion. A correction trained to prefer consistent gains across two-day weather blocks set a new selection low of 0.010263 Brier, compared with 0.010440 for growth and the previous selection best of 0.010301. This reduced error 1.70% against growth (95% paired interval −0.35% to +2.69%). The selection panel has 788 forecasts, including 120 wet targets on ten dates.

Four alternatives used the bounded trend correction, only its decreases, a calibration adjustment, or the correction with calibration. The procedure chose adjustment sizes by the mean gain across two-day blocks minus its estimated standard error, and chose the family on chronological development data. The frozen +15 model retained upward changes of up to five probability points and halved downward changes, limiting them to 2.5 points. Against growth it gained 1.11%, 2.95%, 1.70%, 0%, and 0% on selection at +5, +10, +15, +30, and +60 minutes. At +15 log loss improved from 0.04465 to 0.04150. Across the twelve first wet minutes after a dry spell, Brier worsened from 0.727 to 0.739.

| Reused test period | +15 Brier improvement over growth |
| --- | ---: |
| February 2026 | +1.12% |
| Late autumn 2026 | +1.68% |
| March 2025 | −3.88% |
| April–May 2026 | −1.69% |

On March 7 at 06:50 the challenger raised 56.0% to 60.1% for a dry gauge minute. The next positive increment came four minutes later. The repeated historical comparisons provide little protection against choosing a model that happens to fit these particular storms. The new record is a selection result. [Frozen coefficients](lock.json) · [All scores and error sequences](scores.json)

## Five-minute verification

These replays use the original frozen five-minute departure model that was evaluated in the previous round. All model inputs come from four scans ending ten minutes before issue time and gauge history ending twenty minutes before issue. Both replays score a single gauge minute ending five minutes after issue. An IMS check at 00:43 found the latest available gauge reading was 18.9 minutes old and the assumed 20-minute history was available on that request. [Gauge receipt](../11-gauge/receipts/20261208T004356.json)

### February 12

All 288 target gauge minutes were observed. A missing scan excluded four dry targets. The remaining 284 included all 23 wet targets. On this date the original 37-case weighted sample put the frozen challenger 18.42% behind growth. The complete supported replay put it **9.17% ahead of growth** (Brier 0.054964 versus 0.060515). Calibrated live radar scored 0.053362 and still beat the challenger by Brier. The challenger's improvement over growth on wet minutes outweighed its deterioration on dry minutes. [Time series with original sampled dry minutes](february-12.html) · [Every forecast and label](dense.json)

Replacing this one day’s estimated weighted losses and estimated population size with its 284 observed paired losses changes the eight-week estimate from **4.62% worse to 2.37% better** versus growth. The other dates are still sampled. We chose this date because it had the largest influence. The sign change is a sampling diagnostic and carries no promotion weight.

We replayed the dry sampling 10,000 times on the known day. At the same expected budget of 14.2 dry cases, the original gauge-history sampling gave the wrong sign for the day's Brier difference in 12.5% of draws. Mixing half of the dry budget in proportion to the frozen radar-growth probability reduced that to 1.86%, with inverse-probability weighting in both designs. RMSE of the day’s Brier difference fell from 0.00926 to 0.00534. This precision comparison assumes radar predictions are already available for every origin. Its generality needs testing on days chosen independently of their results. [Sampling replay](sampling.json)

### January half-hour calendar

As a separate check, we fixed all 336 half-hour target times in the first full Monday–Sunday week of the winter panel, January 6–12, without selecting the week by forecast error. Of these, 307 had paired forecasts and only one target minute was wet. Relative to growth the challenger reduced Brier by 21.05%; the four-block paired interval ran from zero to 21.09%. It reduced error by 3.26% relative to calibrated live radar. This week says little about rainy-minute skill. It uses previously studied winter dates. [Half-hour protocol](calendar-protocol.md) · [Coverage and scores](calendar.json)

The next scheduled round has a fixed [full winter census protocol](winter-census-protocol.md). It will keep the earlier dates and models, eliminating the need to select which dry minutes to verify wherever radar is available.
