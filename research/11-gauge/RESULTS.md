# Does recent coastal gauge history improve exact-minute forecasts?

Keep calibrated growth as the +15-minute research champion. Adding the fraction of recent gauge minutes with measurable rain improved selection Brier by 0.67% and reduced log loss from 0.04465 to 0.04423. The paired 95% interval for the relative Brier improvement ran from −1.02% to +1.54%. The same frozen adjustment increased error by 4.43% on a different March. All four replication periods have been studied previously.

| +15 evaluation period | Paired forecasts | Wet minutes / rainy dates | Complete gauge histories | Growth Brier | Gauge Brier | Relative improvement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dec 2025–Jan 2026 selection | 788 | 120 / 10 | 788 | .010440 | .010370 | +0.67% |
| February 2026 | 334 | 26 / 3 | 334 | .002402 | .002386 | +0.64% |
| November–December 2026 | 629 | 150 / 5 | 629 | .031039 | .030631 | +1.32% |
| March 2025 | 268 | 31 / 6 | 244 | .005130 | .005357 | −4.43% |
| April–May 2026 | 132 | 3 / 1 | 127 | .000764 | .000764 | −0.006% |

The trial used an IMS scan ten minutes old at issue time and assumed ten minutes of gauge reporting delay. It fitted a per-horizon adjustment on top of frozen growth. Development compared the fraction of wet minutes in a trailing half hour, a model adding recency, spacing and recent rainfall amounts, and a third model adding a radar interaction. Each required 60 contiguous minutes of gauge observations, using growth alone if any were missing. On the older-to-newer development split all three lost to growth. The simple fraction came closest. We refitted it on both development periods and froze it before selection and replication. The previous study's residual adjustment using wet fractions with older inputs scored .010670 on this same selection panel. The models and input age both differ.

At +5, +10, +15, +30 and +60 minutes, selection Brier improvement against growth was −0.42%, −0.32%, +0.67%, +0.32% and +0.20%. At +15, the mean probability moved from 1.14% to 1.19% against weighted observed rain of 1.47%. The gain on wet minutes outweighed additional dry-minute error. Across 12 wet targets following 30 consecutive dry minutes, mean Brier moved from .727 to .720. On Dec 29 at 09:30 the gauge measured 0.1 mm and the forecast rose from 43.1% to 50.4%. On Jan 12 at 21:40 the forecast rose from 11.0% to 13.2% just after three wet minutes, when the gauge had stopped registering rain.

## Gauge freshness at issue time

The selection gain was +0.73%, +0.67%, +0.58%, and +0.13% when simulating gauge delays of 0, 10, 20, and 40 minutes with frozen coefficients. At 23:14 Jerusalem time on Dec 7, the latest reading returned by IMS was 22:55. A complete history ending ten minutes before request was unavailable. A history ending twenty minutes before request was available. An earlier archived request at 21:27 had readings through 21:05. These snapshots measure observed freshness. First publication times and the distribution of delays across storms remain unknown.

On March 7 at 06:50, the correction raised 56.0% to 60.0% for a dry minute. Eight of the previous 30 readings available under the assumed delay were wet. The gauge next registered rain four minutes after the target. With its dry-sampling weight of 30, that single target accounted for 86% of the net March deterioration. It remains in the score.

The failed March transfer and small spring sample keep this model experimental. A follow-up can use past radar motion to distinguish a departing shower from continuing rainfall, and compare radar-only predictions against gauge adjustments under measured data availability. Test it on development before looking at other storms.

[Model lock](lock.json) · [All selection horizons and errors](selection.json) · [Seasonal replication and delay sensitivity](replication.json) · [Live gauge snapshot](receipts/20261207T231359.json)
