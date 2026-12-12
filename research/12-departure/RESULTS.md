# Projected shower departure and recent gauge rain

Keep calibrated radar growth for +15 minutes. The new model increased selection Brier error by 0.69%, from 0.010440 to 0.010512. The paired 95% interval for relative improvement was −7.23% to +2.65%. The prior gauge-fraction model scored 0.010379 using the same 20-minute reporting delay. All 788 forecasts had complete gauge histories. The target was a positive gauge increment during the minute ending at the requested timestamp. There were 120 such targets on ten dates.

We tested four ways to combine recent rain with the change in projected radar echo between two successive five-minute forecast leads, both calculated from the same scans. Two candidates used gauge history only if the projected echo was stable or rising, or if the decline was small. Two learned interactions between projected change and recent rain. Gauge history ended 20 minutes before the simulated request. Each radar forecast used inputs ending ten minutes before request. We compared models trained on the older period on a more recent development period, then refitted on both before selection. The candidate combining trend, recent wet fraction and their interaction led the four. The separate trend-only comparison did better on development but did worse at +15 on selection. A fresh live check at 23:43 found the newest IMS coastal reading was 18.2 minutes old. A complete hour of readings ending twenty minutes before request was available in this snapshot.

| Lead after request | Selection Brier improvement over growth |
| --- | ---: |
| +5 minutes | +4.88% |
| +10 minutes | −1.03% |
| +15 minutes | −0.69% |
| +30 minutes | −0.10% |
| +60 minutes | +0.02% |

At +15 the new model reduced log loss from 0.04465 to 0.04226 and moved the average probability from 1.14% to 1.26%, closer to the observed weighted frequency of 1.47%. It gained on wet targets, but its larger losses on dry targets raised Brier error. Across twelve first wet minutes after a half-hour dry spell, Brier worsened from 0.727 to 0.815. On January 12 at 21:40, the echo projection fell from 0.750 to 0.604, yet the adjustment raised the probability for a dry minute from 11.0% to 26.3%. The fitted negative coefficient for radar trend allows a falling echo to raise probability. These data do not establish why that coefficient changed sign relative to the motivating hypothesis.

The +15 loss stopped the four seasonal replications. The +5 gain was a secondary selection finding, with a paired interval from +1.74% to +7.88% against growth. We registered a separate +5-only test on a calendar panel chosen without rainfall outcomes. Its decision concerns that lead alone.

[Model lock](lock.json) · [Selection and error cases](selection.json) · [April archive design](archive.md) · [Secondary protocol](five-minute.md) · [Live gauge receipt](../11-gauge/receipts/20261207T234311.json)

## Separate five-minute transfer

Across the four weeks of April 2025, all 168 scheduled target minutes had gauge labels and every one was dry. The four required radar frames were usable for 125 of them. Among those, 114 also had a complete delayed gauge history. The challenger reduced Brier from 0.000008099 to 0.000007993 versus growth, a 1.31% reduction on these dry targets only. The paired interval ranged from 0.42% worse to 4.34% better. This panel cannot verify detection of rain. A post-score count across all 40,274 nonmissing gauge minutes in the 28-day period found 37 wet minutes on three dates. Only seven wet minutes on two dates aligned with the five-minute radar clock. No change to the schedule could supply the five wet dates required by the registered test on this calendar.

For the next round, fix a longer winter calendar before scoring. Count eligible wet dates, preserve every eligible wet target and sample dry targets by radar risk with known inclusion weights. Keep a separate outcome-independent calendar score and report the number of observed wet dates in it. [Frozen five-minute predictions, coverage and uncertainty](five-minute.json)
