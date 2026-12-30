# Which additions improve the Coast forecast?

**December 17, 2026.** Experiment 5 had the lowest future Brier score. Directing the blur along the estimated radar motion lowered the mean error by 1.30% against Phase 51 and by 0.079% against the original hybrid. It won with or without Kfar. The gain against Phase 51 came from dry windows. Wet error increased in each of four storm groups, and +15 error increased on 53 rain starts.

## Matched scores

Every row uses the same 561 v2-centered issues in the [Coast history](../coast-history/README.md) on nine UTC dates from November 26 to December 6 and 1,683 future pairs, including 436 wet outcomes. The scorer weighs +15, +30 and +60 equally. The onset column covers only the cases dry at Now and wet at +15. The Kfar column gives the overall mean after removing the station at inference. All other columns use the full inputs.

| Forecast | +15 | +30 | +60 | Mean | Without Kfar | Onset +15 |
|---|---:|---:|---:|---:|---:|---:|
| Phase 51 | 0.094463 | 0.118488 | 0.153021 | 0.121991 | 0.122212 | 0.311482 |
| Original hybrid | 0.092026 | 0.117313 | 0.152176 | 0.120505 | 0.120776 | 0.353125 |
| 2. Local ranks at +15 | 0.093865 | 0.117313 | 0.152176 | 0.121118 | 0.121386 | 0.362090 |
| 3. Local ranks at later leads | 0.092026 | 0.117883 | 0.152787 | 0.120899 | 0.121171 | 0.353125 |
| 4. Local trend | 0.092950 | 0.117313 | 0.152176 | 0.120813 | 0.121071 | 0.364427 |
| **5. Motion** | **0.091757** | **0.117306** | **0.152167** | **0.120410** | **0.120681** | 0.351620 |
| 7. Station recency | 0.093115 | 0.117313 | 0.152176 | 0.120868 | 0.121438 | 0.336775 |
| 8. Chronological ensemble | 0.093816 | 0.117313 | 0.152176 | 0.121102 | 0.121368 | 0.346056 |

**Experiment 1** averaged the Phase 59 Now probabilities with a Gaussian width of one pixel on the same 25×25 patch. It reduced Brier from 0.108800 to 0.106228 on these 561 issues, with 142 wet windows. This tests one location. Regional selection and threshold fitting use the regional issue calendar and its original sampling weights.

**Experiment 6** needs receipt timestamps for older scan sequences. The v2-centered rows assume fixed reporting delays. The [candidate replay](candidate.py) therefore checks acquisition using the December 12–17 receipt log, including issues without timely scans.

## Controlled changes

Each experiment changes one part of the original hybrid. The +15 forecast uses a 25% radar share. At +30 and +60 the difference between mean and central radar probability adjusts Phase 51 log odds.

- **2 and 3.** Apply Phase 59 to the projected fields at each lead with the latest two observed rank maps held at their issue-time values. Replace either the +15 radar probabilities or the later radar contrasts.
- **4.** Add half the change in square-root local mean rank to +15 hybrid log odds. Both ranks use the same 3×3 footprint.
- **5.** Keep the original spatial variances and add timing uncertainty of half a five-minute step. For velocity vector v in pixels per step the covariance is σ²I + 0.25 vvᵀ. Normalize each kernel over the 25×25 patch. Zero motion recovers the original hybrid.
- **7.** Use 12.5% radar at +15 if Coast measured rain 20–29 minutes ago or Kfar measured rain 30–39 minutes ago. Otherwise use 25% with a Kfar measurement in that interval and 37.5% without one. Each full snapshot has a Kfar report at age 30 minutes. This experiment tests recent rainfall and a simulated outage. It cannot identify an effect of natural variation in receipt lag.
- **8.** Train three +15 logistic models with unit L2 penalty on all coefficients. The first uses projected square-root coverage, rank and persistence at the center. The second adds the latest square-root local rank and its change. The third adds motion-weighted means of the three raw projected fields. Use five expanding chronological folds with at least three days between successive training and validation issues. Learn nonnegative weights summing to one by minimizing Brier on the 941 out-of-fold predictions. The resulting weights were 0%, 62.9% and 37.1%. Refit each component on 1,333 training issues. Use their weighted prediction for the 25% radar share. No frozen model predictions enter the stack fit.

The outage experiment removes all Kfar station records before reconstructing Phase 51 and hides Kfar from the recency rule. Coast remains the verifier. Training data and model coefficients stay fixed.

## Uncertainty and reproduction

The paired 95% interval for the change in mean error from experiment 5 was −0.003297 to +0.000334 against Phase 51 and −0.000178 to −0.000004 against the original hybrid. These are 5,000 paired resamples of issue dates. Nearby dates can share storms. These dates have informed past choices, and the intervals omit adjustment for multiple comparisons. The [full results](extensions.json) include wet errors in chronological storm order. Select by Brier and fit decision thresholds separately through the [decision pipeline](../coast-benchmark/DECISIONS.md).

Build the feature bank and original hybrid CSV using the [reproduction steps](README.md#reproduction), then run these commands from the repository root. The replay checks the original hybrid and the single-issue motion predictor within an absolute tolerance of 1e−12.

```sh
uv run --locked python research/coast-transfer/extensions.py "$DATASET" "$PANEL" "$OUT/hybrid.csv" "$OUT/extensions.json"
uv run --locked python -m unittest discover -s research/coast-transfer
```
