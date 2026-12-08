# Can approaching offshore echoes recover missed rain onsets?

The primary target is measurable rain in the single gauge minute ending 15 minutes after a simulated issue at Tel Aviv Coast. The latest radar image is ten minutes old at issue. All projections and offshore-sector statistics come from scans already available under that assumption. The historical archive does not contain actual receipt times.

The experiment let a stronger 35- or 40-minute projection raise the 25-minute scan-lead probability if the echo was not receding. Four versions used the raw difference or weighted it by offshore echo coverage, intense echo coverage or the excess of offshore over inland coverage. Coefficients minimize weighted squared error with a small ridge penalty and are constrained to [0,1]. The model family was chosen on the later development period after fitting on the earlier one. Coefficients were then refitted on both and frozen. All four fitted zero weight on early development. The selected family refitted to zero as well. On the fixed 788 forecasts its Brier was 0.01043978, identical to calibrated growth. Calibrated live radar scored 0.01079132. Keep growth.

A separate diagnostic applied a quarter of the available upward correction regardless of training. This lowered onset-only Brier from 0.7274 to 0.7008 on the 12 fixed-panel onsets, while overall Brier deteriorated by 0.17% (paired two-day 95% interval for skill −0.60% to +0.27%). Of the 108 queries raised by over 0.1 percentage point, ten were wet at target. Of the other 98, 63 got rain in the following 15 minutes. These are unweighted case counts in a rain-enriched sample. On the dense 2025 winter calendar, 27 of 442 raised queries verified wet. Of the 415 dry targets, only 119 got rain in the next 15 minutes, 293 stayed dry and three had incomplete follow-up.

| Period | Fixed quarter, Brier skill vs growth | Target minutes |
| --- | ---: | ---: |
| Fixed selection | −0.17% | 788 |
| February weighted | +0.89% | 334 |
| November weighted | +0.79% | 629 |
| Winter 2025 dense | −0.29% | 14,618 |
| January 2026 dense | −0.21% | 3,446 |
| February 2026 dense | −0.09% | 6,374 |
| March 2026 dense | −1.84% | 2,815 |

The intervention raised January 1 at 17:40 from 1.22% to 9.54%. Five dry minutes preceded 0.4 mm at target, followed by five wet minutes. On January 9 at 16:35 it raised 0.35% to 4.09% with dry readings through five minutes on either side. Looking at rain later explains some timing misses but does not change the target. A subsequent experiment could estimate arrival-time bias from the same storm's previously observed displacement errors, with timestamps truncated before issue. These calendars have been used in earlier experiments. Scores do not constitute fresh confirmation.

Machine-readable estimates include NLL, wet and dry contributions, forecast and observed means, sampled rain dates, onset losses, error traces and paired two-day intervals against both calibrated references. The February weighted and dense periods overlap.
