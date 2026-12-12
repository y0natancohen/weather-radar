# Exact-minute probability confirmation

Registered decision **CONFIRMED** for the frozen **growth** model at +15 minutes with a 10-minute-old scan. Rain means a positive one-minute gauge increment at the requested time. Skill represents the reduction in Brier error compared with the calibrated live radar reference. Each panel and its confidence intervals cover origins with usable radar and gauge data. Positive Brier gain favours the finalist. Pooled results use independent resampling of two-day blocks within each season.

| Panel (10-minute scan age) | Horizon | Wet / sampled | Wet dates | Reference Brier | Finalist Brier | Skill | 95% interval for Brier gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| selection | +5 | 120 / 788 | 10 | 0.011354 | 0.011439 | -0.8% | -0.001592 to +0.000965 |
| selection | +10 | 120 / 788 | 10 | 0.011370 | 0.010689 | 6.0% | -0.000197 to +0.001702 |
| selection | +15 | 120 / 788 | 10 | 0.010791 | 0.010440 | 3.3% | +0.000028 to +0.000743 |
| selection | +30 | 120 / 788 | 10 | 0.012276 | 0.011993 | 2.3% | -0.000029 to +0.000657 |
| selection | +60 | 117 / 788 | 10 | 0.014080 | 0.013849 | 1.6% | -0.000165 to +0.000714 |
| february | +5 | 26 / 334 | 3 | 0.002238 | 0.002061 | 7.9% | +0.000002 to +0.000430 |
| february | +10 | 26 / 334 | 3 | 0.002407 | 0.002214 | 8.0% | +0.000003 to +0.000466 |
| february | +15 | 26 / 334 | 3 | 0.002584 | 0.002402 | 7.1% | +0.000001 to +0.000469 |
| february | +30 | 27 / 334 | 3 | 0.002848 | 0.002688 | 5.6% | +0.000002 to +0.000398 |
| february | +60 | 27 / 334 | 3 | 0.004216 | 0.004884 | -15.8% | -0.002116 to +0.000076 |
| november | +5 | 149 / 629 | 5 | 0.033679 | 0.031468 | 6.6% | -0.001390 to +0.007887 |
| november | +10 | 150 / 629 | 5 | 0.032210 | 0.031971 | 0.7% | -0.000235 to +0.000999 |
| november | +15 | 150 / 629 | 5 | 0.031857 | 0.031039 | 2.6% | +0.000203 to +0.001472 |
| november | +30 | 150 / 629 | 5 | 0.035721 | 0.034992 | 2.0% | -0.000123 to +0.001802 |
| november | +60 | 150 / 629 | 5 | 0.041194 | 0.040076 | 2.7% | +0.000015 to +0.002927 |
| pooled | +5 | 175 / 963 | 8 | 0.012833 | 0.011971 | 6.7% | -0.000386 to +0.002740 |
| pooled | +10 | 176 / 963 | 8 | 0.012450 | 0.012242 | 1.7% | -0.000036 to +0.000520 |
| pooled | +15 | 176 / 963 | 8 | 0.012449 | 0.012052 | 3.2% | +0.000115 to +0.000698 |
| pooled | +30 | 177 / 963 | 8 | 0.013926 | 0.013574 | 2.5% | +0.000024 to +0.000788 |
| pooled | +60 | 177 / 963 | 8 | 0.016677 | 0.016743 | -0.4% | -0.001248 to +0.000885 |

## Reliability and warning diagnostics

For the pooled confirmation at +15 minutes, read each probability range against the weighted fraction of gauge minutes with measurable rainfall. The nearby gauge and inverse-sampled dry minutes limit how precisely these rates transfer to another location.

| Forecast range | Mean forecast | Measured wet rate | Sampled forecasts | Distinct wet dates |
|---|---:|---:|---:|---:|
| 0%–1% | 0.4% | 0.2% | 546 | 6 |
| 1%–2% | 1.6% | 11.4% | 100 | 5 |
| 2%–5% | 3.5% | 8.1% | 62 | 5 |
| 5%–10% | 7.1% | 37.2% | 43 | 6 |
| 10%–20% | 14.7% | 34.0% | 53 | 8 |
| 20%–40% | 27.8% | 40.6% | 72 | 8 |
| 40%–60% | 49.5% | 56.3% | 87 | 6 |

At a diagnostic alert threshold of 10%, the reference detected 108/176 wet target minutes and the finalist detected 108/176. For the first wet minute after 30 consecutive dry minutes, detection was 4/10 and 3/10 respectively. Paired log loss fell from 0.05008 to 0.04701.

Coverage, climatology comparisons, NLL and 5-minute scan-age sensitivity appear in [results.json](results.json). Calibration bins include sample counts, rainy dates, inverse-sampling weights and observed rates. At the fixed 10% alert diagnostic, onset counts include only exact target minutes that were wet after 30 consecutive observed dry minutes. A shower beginning between scheduled target minutes cannot be included in these onset counts. A nonzero infinite-log-loss case count denotes a forecast of zero probability for a realized outcome. [Reliability table](reliability.csv)
