# Learning from observed and projected radar for Now

Selected for the regional Now forecast by paired Brier score. No minimum rain probability or manual report override. No changes to later leads.

## Training

Run `uv run --locked python research/59-local/train.py`. It repeats model selection, refits, checks the frozen coefficients and scores both evaluation samples. All models predict the same eligible rows. Verification uses the five complete gauge minutes centered at issue via `rain_target.labels`. The separate v2-centered benchmark covers future Coast leads only.

The inputs pair [Phase 57 projections](../57-now/README.md) with unprojected radar. For each matching issue minute in local.csv.gz, use the Phase 32 IMS archive at issue minus 10 and 15 minutes. Sum the echo mask and rank from models.image_fields in a 3×3 square centered on Tel Aviv Coast. All 13,686 distinct scan times were available. Divide each sum by nine. Zeros contribute to the mean. No phone positions or reports entered the fit.

Fit five-class softmax by weighted log likelihood. Retain the sampling weights to recover the archive design. Extra weight for wet labels would change the probability being estimated. Compare projected features alone and with local coverage, rank or both, raw and square-root transformed. Compare L2 strengths 0.25, 1, 4 and 16. Choose the lowest weighted binary log loss on validation to penalize confidently wrong probabilities. The 1% and 50% cutoffs below are diagnostics only.

Train on 5,464 issues before January 2026 local time. Validate on 2,721 issues in January–June. Remove rows whose input or verification windows cross a split. The winner added square roots of both local mean ranks with L2 strength 0.25. Refit on both earlier partitions. The comparison with Phase 57 therefore includes more training data as well as different inputs and regularization.

## Retrospective checks

Historical results use 2,669 issues from July through early December. The independent data source for recent.csv.gz is the local capture from December 10 16:10 through December 17 05:50 UTC. Keep only issues where all four IMS scans had reached the collector by issue and all five Coast gauge minutes were available at extraction. Use the live two-step projection and the same local sums. Score these 791 issues with unit weights. Missing inputs and gauge readings exclude an issue. Receipt filtering can change which storms qualify. The latest gauge readings may be revised.

| Sample and model | Binary log loss | Brier | Five-class ranked score | Wet windows below 1% | Wet windows above 50% | Dry windows above 50% |
|---|---:|---:|---:|---:|---:|---:|
| Historical single-minute | .16840 | .04341 | .02553 | 21.0% | 25.2% | 0.29% |
| Historical Phase 57 | .10641 | .02912 | .01937 | 2.1% | 57.9% | 0.77% |
| Historical candidate | .10151 | .02795 | .01931 | 2.3% | 56.1% | 0.39% |
| Recent single-minute | .14123 | .03978 | .02280 | 5/56 | 20/56 | 6/735 |
| Recent Phase 57 | .10463 | .03103 | .01966 | 2/56 | 41/56 | 16/735 |
| Recent candidate | .09949 | .02917 | .01799 | 1/56 | 35/56 | 11/735 |

The candidate still underpredicts on average. Historical mean probability was 5.08% against 7.02% observed. Recent mean was 6.54% against 7.08% observed. Phase 57 detected more wet windows above 50%. The candidate reduced false alarms relative to Phase 57 and improved overall probability scores. Both samples informed exploration, consecutive windows can share a storm and the labels come from one gauge. The release uses all available out-of-training rows for threshold fitting.

The December 17 incident replay gave 48.1% at 07:55 and 16.5% at 08:00 local time. The latter remains a miss. A report after issue cannot serve as an input to that forecast.
