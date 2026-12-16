# Rain around issue time

The old Now calibration estimated a positive gauge increment in a single minute. Its logistic transform of projected coverage topped out at 55.16% rain. Every cell also inherited the same conditional intensity fractions from +15.

The new model estimates rain across five gauge increments ending at issue −2 through issue +2 minutes. It uses the Phase 42 thresholds of 0, 0.1, 0.2, 0.3–0.6 and ≥0.7 mm. The +2 minute readings enter only as historical labels. At inference the four scans end ten minutes before issue. The model uses the square root of projected coverage, smoothed projected echo rank and persistence. Softmax gives five probabilities. The grid transmits their wet sum and conditional wet shares per cell. Other leads are unchanged.

## Replay

Run `uv run --locked python research/57-now/fit.py` to check the frozen model without overwriting it and score the frozen projections. Each row is one issue at Tel Aviv Coast, identified by UTC epoch minute. The projection archive uses the Phase 07 scan-lead 10 regular and manifest samples, excludes enriched-only sampling and deduplicates by scan. Match the Phase 32 radar inventory at issue −25, −20, −15 and −10 minutes. Use Phase 05 features at step 2 at the Coast pixel. Empty final frames were encoded as zero features. Eight of 10,865 candidate issues lacked usable inputs or complete labels. Regular scans have unit weight. Manifest-only scans use the Phase 07 design weights. Historical file availability does not establish live receipt time.

Fit on 5,464 issues before January 2026 local time. Evaluate on 5,393 later issues through early December. The two scores below use the same five-minute target for all models. Lower is better. The coverage control refits the same multinomial model without rank or persistence.

| Model | Brier | Five-class ranked probability score | Brier for rank ≥5 |
|---|---:|---:|---:|
| Old single-minute model | 0.020685 | 0.012497 | 0.239926 |
| Coverage control | 0.014796 | 0.010486 | 0.101793 |
| Coverage, rank and persistence | 0.014828 | 0.009984 | 0.093020 |

The change of target and refit account for most of the overall binary improvement. The full model improves intensity and strong-echo scores over the control while slightly increasing overall binary error. Among 98 high-rank issues, 88 were wet. Consecutive issues can share a storm. This sample gives no basis for assigning 99% to every strong echo.

At a 50% threshold, weighted detection on wet windows increased from 34.4% to 63.5%. The weighted false-positive rate on dry windows rose from 0.22% to 0.65%. Check calibration prospectively on additional storms and dry spells, especially away from the Coast gauge. No user tags were used for fitting.
