# Why the expanded five-class radar model lost at +15 minutes

The expanded model assigned too little probability to rain. On the 963 previously scored Tel Aviv Coast forecasts, weighted mean rain probability fell from 1.25% with the smaller model to 0.47% with the expanded model. The weighted observed rate was 1.72%. The underestimate occurred in both periods. February verified at 0.38% against an expanded forecast of 0.14%. Late November–December verified at 4.36% against 1.13%.

## Change one component at a time

These comparisons use identical cases, labels, sampling weights and issue times. Each expanded table uses only training data that predate its evaluation period. Lower ranked probability score is better.

| Model or intervention | Ranked probability score |
|---|---:|
| Smaller radar model | 0.009558 |
| Expanded radar model anchored to the historical gauge class frequencies | 0.011009 |
| Same expanded inputs and bins, using their observed training class frequencies | 0.009569 |
| Smaller model’s rain probability with expanded model’s wet intensity shares | 0.009537 |
| Expanded model’s rain probability with smaller model’s wet intensity shares | 0.011032 |
| Calibrated growth rain probability with fixed wet shares (champion) | 0.009530 |
| Calibrated growth rain probability with expanded wet shares | 0.009479 |

The expanded training archive had 1.65% wet targets before February and 1.67% before the late-year evaluation. The corresponding complete gauge histories had wet rates of 0.61% and 0.51%. Reweighting the expanded archive to match these lower frequencies reduced its mean held-out rain forecast from 1.25% to 0.47%. Removing this reweighting while retaining the same cases, radar features, bins and smoothing strength closed **99.2%** of the expanded model’s excess error over the smaller model. Both interventions are retrospective. Storm-focused archive sampling and seasonal differences limit transfer of either choice to new dates.

Swapping only the rain probability and only the conditional intensity shares gives a second check. Averaging the two possible swap orders attributes +0.001473 ranked probability error to the rain probability and −0.000022 to the intensity shares. Of the total excess error, 41.0% occurred at the any-rain threshold, 31.3% at light-or-heavier, 23.2% at moderate-or-heavier and 4.5% at heavy. Lower probability of any rain also reduces the unconditional probability above each higher threshold.

## Very light versus light

The fixed panels contained 26 very light outcomes on seven dates and 23 light outcomes on six dates. **All 49 recorded exactly 0.1 mm in the target minute.** Each of the 23 light cases had one additional 0.1 mm increment elsewhere in the centered five-minute window. Here the distinction depended entirely on a nearby second increment, including cases where it came after the target. Future gauge measurements serve only to construct the verification label.

Among just those 49 outcomes, light occurred in 46.9%. The champion assigned a constant 42.8% probability to light conditional on one of the two lightest classes occurring. The expanded model’s mean conditional forecast was 38.4%. Its Brier error for this restricted question was 0.265, versus 0.251 for the champion. Its conditional light probability ranked a light outcome ahead of a very light one in 43.4% of all light–very-light pairs, crediting ties by one half. A constant forecast gives 50%. Raw projected radar growth alone ranked 56.4% of pairs correctly. These 49 minutes share storms, so the ranking provides an error diagnosis with limited precision.

On December 2, 2026 at 05:15 local, the gauge verified Very light. The smaller model assigned 20.7% to any rain, versus 6.7% for the expanded model. At 01:35, the gauge verified Light and the same probabilities were 34.2% versus 14.8%. These examples had the largest increases in individual ranked probability error within their respective classes.

The script checks all four reconstructed published scores in each historical panel and their pooled result against phase 32 to absolute tolerance 1e-12. The comparisons are diagnostic and were not used to establish a new winner. [Machine-readable scores and cases](diagnosis.json) · [Reproducible calculation](diagnosis.py)
