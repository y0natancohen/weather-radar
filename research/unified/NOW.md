# Current rain

Compare smoothed Phase 59 with the unsmoothed center, equal blending, a 25% center blend, logistic recalibration and a logistic correction with local echo trend. Fit the two logistic models only on the weighted historical out-of-training cohort. Keep the same regional conditional intensity fractions. Fit an F1 threshold per candidate using historical weights and the established tie break. Evaluate the 791 receipt-time observations without refitting. Compare Brier, ranked probability score, log loss, absolute calibration bias, precision, recall, F1, false alarms and misses on those identical five-minute labels. Report an interval resampling whole UTC dates. These retrospective examples at Coast informed past model development.

Run `uv run --locked python research/unified/current.py` and compare the JSON with current.json.

## Findings

Training used 2,669 weighted historical cases. On the 791 receipt forecasts (56 wet) smoothed Phase 59 retained the lowest Brier and ranked score. A quarter of the unsmoothed center raised precision 0.66 percentage points but lost two detections. The probability corrections worsened the mean calibration error. [Scores, coefficients of the decision rule and paired daily intervals](current.json)

| Method | Brier | Ranked score | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Smoothed | .028682 | .017776 | 61.8% | 83.9% | 71.2% |
| Center | .029167 | .017994 | 63.2% | 76.8% | 69.4% |
| Half center | .028883 | .017869 | 62.5% | 80.4% | 70.3% |
| Quarter center | .028772 | .017819 | 62.5% | 80.4% | 70.3% |
| Logistic | .031823 | .019184 | 61.8% | 83.9% | 71.2% |
| Logistic with trend | .031829 | .019186 | 61.8% | 83.9% | 71.2% |

These comparisons use one gauge. The release keeps smoothed Phase 59 for Now. Its historical cutoff equals the current full refit cutoff.
