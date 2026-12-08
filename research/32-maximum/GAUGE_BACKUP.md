# Five-class forecast using the coastal gauge alone

At +15 minutes the fallback reduced ranked probability error **7.40%** against the frequencies from the corresponding training period. The 95% paired two-day interval was **+0.39% to +8.64%**. Performance varied by calendar. February had a 1.41% error increase and late November–December had an 8.56% reduction. The replay scores the gauge method at every eligible minute, regardless of radar availability. Radar outages can have a different distribution from this all-minute sample.

## Held-out minutes

| Local target dates | Eligible / scheduled | Dry | Very light | Light | Moderate | Heavy | +15 backup RPS | +15 baseline RPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| February 1–28, 2026 | 40,316 / 40,320 | 40,187 | 35 | 16 | 63 | 15 | 0.001990 | 0.001962 |
| November 23–December 6, 2026 | 20,156 / 20,160 | 19,351 | 122 | 92 | 266 | 325 | 0.027050 | 0.029584 |
| Combined | 60,472 / 60,480 | 59,538 | 157 | 108 | 329 | 340 | 0.010343 | 0.011169 |

All five leads share these target minutes. The centered five-minute verification window excludes two minutes at each calendar boundary. All remaining targets had a complete prior gauge hour at all leads. The 157 Very light target minutes occurred on 11 dates; the 108 Light target minutes occurred on eight. The entire historical minute archive was available for training under the calendar protections below.

| Lead | Reduction in ranked probability error | 95% paired interval |
|---|---:|---:|
| +5 min | 7.37% | +2.33% to +8.73% |
| +10 min | 7.33% | +1.29% to +8.62% |
| +15 min | 7.40% | +0.39% to +8.64% |
| +30 min | 7.25% | −0.28% to +8.49% |
| +60 min | 6.66% | +1.88% to +8.12% |

At +15 the individual Brier-score reductions were 9.15% for Dry, 1.30% for Very light, 1.15% for Light, 2.84% for Moderate and 3.40% for Heavy. The forecasts underestimated the held-out rain rate, particularly in the wetter second calendar. For example, Heavy rain received 0.373% probability on average and occurred in 0.562% of scored minutes. The two-day intervals quantify sampling variation within these two previously studied seasons.

## Replay and missing observations

For target minute T and lead H, the request time is T−H. The latest permitted gauge minute ends at T−H−20 minutes. The 20-minute reporting delay is a replay assumption. Actual publication receipts for these historical observations are unavailable.

The model groups complete one-hour histories by time since the last measured tip (up to 10, 11–30, 31–59, or over 59 minutes) and total rain (0, 0.1–0.2, 0.3–0.9, or at least 1.0 mm). A third feature uses the previous three days, disjoint from that hour, to count wet minutes among observed minutes. Its categories are zero, below 1%, at least 1%, and insufficient observations (under 80%). Within each group, 100 pseudo-observations shrink its five class frequencies toward the lead-specific training frequencies. A missing minute in the required gauge hour switches the forecast to the training frequencies. Neither archive gaps nor missing inputs become zero rain.

Each calendar used a separate model fit exclusively on earlier observations. Fitting stopped 60 minutes before the first day in each test period; no training feature or verification window could intersect either protected calendar. Held-out predictions can use earlier gauge readings from their own calendar once the simulated publication delay has elapsed. The final fitted tables exclude both protected calendars and their overlapping histories. At +15 the final fit had 1,663,591 measured targets, including 1,298 Very light, 829 Light, 2,565 Moderate and 3,802 Heavy. Among them 72,871 had incomplete prior hours and used the baseline. Early sparsely reported archives are represented only when target windows are complete, which can favor sustained rainfall in those years.

Class definitions and ranked probability score match the radar evaluation. Each forecast consists of five probabilities summing to one. Paired uncertainty resamples two-day blocks independently inside each calendar with 2,000 seeded draws. The JSON contains both replay scorecards, class Brier scores, fitted probabilities, training counts and missing-input coverage.

[Scores and frozen backup](gauge-backup.json) · [Reproducible evaluation](gauge_backup.py)
