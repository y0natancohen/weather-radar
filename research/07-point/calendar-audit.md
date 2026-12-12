# Hourly calendar audit

Every scheduled hourly scan had the same inclusion rule. A +15-minute forecast at a simulated issue time of 10 minutes after the scan verifies against the single gauge minute ending 25 minutes after the scan. Each usable forecast has weight one. These dates overlap the original confirmation study; the change of sampling design checks generalization across times within those storms. The block intervals resample two-day blocks within each period.

| Panel | Horizon | Scheduled | Numeric gauge labels | Usable wet / all wet | Usable dry / all dry | Wet dates scored | Reference Brier | Growth Brier | Relative skill | 95% interval for Brier gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| february | +5 | 670 | 670 | 2 / 2 | 526 / 668 | 2 | 0.004517 | 0.004132 | +8.5% | -0.000020 to +0.001030 |
| february | +10 | 670 | 670 | 1 / 1 | 527 / 669 | 1 | 0.002892 | 0.003272 | -13.1% | -0.000906 to +0.000001 |
| february | +15 | 670 | 670 | 2 / 2 | 526 / 668 | 2 | 0.003734 | 0.003787 | -1.4% | -0.000762 to +0.000564 |
| february | +30 | 670 | 670 | 1 / 1 | 527 / 669 | 1 | 0.002398 | 0.002780 | -15.9% | -0.001017 to +0.000101 |
| february | +60 | 670 | 670 | 3 / 3 | 525 / 667 | 2 | 0.004701 | 0.004455 | +5.2% | -0.000079 to +0.000812 |
| november | +5 | 334 | 334 | 11 / 11 | 285 / 323 | 4 | 0.030773 | 0.028757 | +6.6% | +0.000177 to +0.004882 |
| november | +10 | 334 | 334 | 16 / 16 | 280 / 318 | 5 | 0.047208 | 0.046658 | +1.2% | +0.000109 to +0.001153 |
| november | +15 | 334 | 334 | 9 / 9 | 287 / 325 | 5 | 0.020978 | 0.021335 | -1.7% | -0.002691 to +0.001566 |
| november | +30 | 334 | 334 | 11 / 11 | 285 / 323 | 5 | 0.037611 | 0.036812 | +2.1% | -0.001046 to +0.002927 |
| november | +60 | 334 | 334 | 15 / 15 | 281 / 319 | 4 | 0.046040 | 0.045074 | +2.1% | -0.000384 to +0.003220 |
| pooled | +5 | 1004 | 1004 | 13 / 13 | 811 / 991 | 6 | 0.013949 | 0.012978 | +7.0% | +0.000162 to +0.002142 |
| pooled | +10 | 1004 | 1004 | 17 / 17 | 807 / 987 | 6 | 0.018811 | 0.018857 | -0.2% | -0.000460 to +0.000312 |
| pooled | +15 | 1004 | 1004 | 11 / 11 | 813 / 993 | 7 | 0.009929 | 0.010091 | -1.6% | -0.001029 to +0.000637 |
| pooled | +30 | 1004 | 1004 | 12 / 12 | 812 / 992 | 6 | 0.015047 | 0.015005 | +0.3% | -0.000745 to +0.000898 |
| pooled | +60 | 1004 | 1004 | 18 / 18 | 806 / 986 | 6 | 0.019551 | 0.019046 | +2.6% | -0.000112 to +0.001373 |

1,290 forecast values shared with the earlier sampled replay matched to numerical precision. Full NLL scores, calibration, paired intervals, and the results at the fixed alert cutoff are in [calendar-audit.json](calendar-audit.json).
