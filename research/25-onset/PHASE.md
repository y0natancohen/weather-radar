# Estimate arrival timing from previously observed radar errors

A westward approach correction helped some exact-minute onsets but raised too many dry forecasts. This experiment asks if the direction of the correction can be estimated before issuing it. It estimates a translation from the oldest two scans, then compares that translation's five-, ten- and fifteen-minute projections of the second scan with the fourth scan observed ten minutes later. The match uses smoothed echo occupancy over a patch centered just west of the coastal gauge. If the ten-minute projection matches best, the forecast is unchanged. A tie with the ten-minute projection also leaves it unchanged. A faster or slower match moves the target projection toward a lead five minutes later or earlier, respectively. The latest observation is ten minutes old at simulated issue. The only gauge measurement is the label at the target.

Development compared a shared coefficient, confidence weighting and direction-specific coefficients. All three fitted zero on the older development split and tied on the newer split. Refitting the first tied model on both splits produced a 13.7% weight on the corrected forecast. The resulting comparison therefore assesses a weakly identified coefficient. It is not an independent prospective validation.

| Weighted replay | Queries | Changed by over 0.1 percentage point | Brier skill vs growth | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Fixed selection | 788 | 50 | +0.091% | −0.157% to +0.514% |
| February | 334 | 9 | +0.858% | −0.0003% to +1.792% |
| November | 629 | 36 | +0.082% | −0.065% to +0.288% |

Fixed selection Brier was 0.01043027, compared with 0.01043978 for growth and 0.01079132 for calibrated live radar. NLL was 0.04448 compared with 0.04465 for growth. The twelve selection onsets got slightly worse, from 0.72739 to 0.72992 Brier. The strongest positive case raised December 28 at 11:00 from 11.19% to 13.46%, during an already continuous wet spell. The strongest negative case cut January 1 at 15:35 from 40.83% to 38.10% despite rain at the gauge. Keep growth for +15.

## Dense calendar replay

| Period | Supported targets | Wet targets | Substantially changed | Brier skill vs growth | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| winter | 14,618 | 146 | 132 | +0.03% | -0.33% to +0.23% |
| january | 3,446 | 9 | 3 | +0.03% | -0.51% to +0.65% |
| february | 6,374 | 26 | 17 | +0.71% | -0.02% to +1.78% |
| march | 2,815 | 1 | 10 | +2.33% | -1.80% to +10.01% |

These calendars retain all eligible radar queries. When all candidate lead projections were exactly equal, no phase calculation could change the result. The February dense and weighted rows share weather.
