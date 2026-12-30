# Do learned radar projections improve rain forecasts?

**The strongest result is at +60 on the grid.** At Coast, the regional forecast with dual-flow features scored 0.047974 Brier on the pooled sample. The same refit without those extra features scored 0.050233. The paired 95% interval for the change ran from −0.00504 to +0.00020. On the smaller receipt sample, rank LK narrowly beat dual. The pooled evidence supports further testing at +60.

The refit alone explains much of the gain over the served grid. At +15 it beat every tracker arm. At +30 the original combined tracker beat dual. At each horizon, the paired grid intervals for dual against the refit, combined and rank LK all include zero. Among the listed arms, rank LK scored best on historical radar confirmation but lost to dual on pooled grid Brier at all three leads.

**The current Coast station forecast still wins the main comparison.** Its mean Brier on registered v2 was 0.120410 against 0.121275 for the dual blend. The tiny +30 gain did not offset losses at +15 and +60. The blend improved on all three leads in December, with only three wet storms. Dropping early training issues preserved the overall direction of these findings.

## When a wet forecast turns dry

Across the pooled grid sample, observed rain at issue followed by a below-1% forecast that verified wet occurred 22, 26 and 38 times with the served model. Dual reduced these counts to 1, 1 and 0. Rank LK also reduced them to 2, 3 and 0. These counts refer to one gauge and overlapping storm periods. They cannot diagnose a specific forecast.

Dual raised recall and reduced precision at every grid lead. At +30, recall rose from 0.751 to 0.896 while precision fell from 0.423 to 0.355. F1 fell from 0.542 to 0.508. When rain stopped, dual had higher Brier than the served grid and the refit at all leads.

| Pooled grid lead | Continuing, served | Continuing, refit | Continuing, dual | Clearance, served | Clearance, refit | Clearance, dual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| +15 | 0.672 | 0.203 | 0.198 | 0.010 | 0.152 | 0.180 |
| +30 | 0.702 | 0.328 | 0.291 | 0.010 | 0.112 | 0.119 |
| +60 | 0.851 | 0.462 | 0.426 | 0.012 | 0.091 | 0.093 |

## Rain probability

Lower Brier is better. The dual network won radar selection. Compare it with rank LK to measure the effect of changing the projected coverage. Compare it with the refit to measure the effect of adding all four projected features. The receipt-only grid panel is part of the pooled panel.

| Sample | Lead | Served | Refit | Combined | Rank | Smooth 10 | Single | Dual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Grid pooled | +15 | 0.044112 | 0.026187 | 0.027134 | 0.027566 | 0.027566 | 0.027745 | 0.027282 |
| Grid pooled | +30 | 0.045059 | 0.035402 | 0.033127 | 0.034782 | 0.034475 | 0.033664 | 0.034085 |
| Grid pooled | +60 | 0.057115 | 0.050233 | 0.049775 | 0.050237 | 0.051300 | 0.049400 | 0.047974 |
| Grid pooled | Mean | 0.048762 | 0.037274 | 0.036679 | 0.037528 | 0.037780 | 0.036936 | 0.036447 |
| Grid receipt | +15 | 0.047443 | 0.032705 | 0.033338 | 0.032727 | 0.034769 | 0.034264 | 0.033459 |
| Grid receipt | +30 | 0.054926 | 0.040790 | 0.040446 | 0.039291 | 0.040219 | 0.039467 | 0.038859 |
| Grid receipt | +60 | 0.048527 | 0.047377 | 0.047056 | 0.046926 | 0.047976 | 0.047528 | 0.047169 |
| Grid receipt | Mean | 0.050299 | 0.040290 | 0.040280 | 0.039648 | 0.040988 | 0.040420 | 0.039829 |
| Coast v2 | +15 | 0.091757 | 0.092683 | 0.092898 | 0.093002 | 0.092521 | 0.092701 | 0.092418 |
| Coast v2 | +30 | 0.117306 | 0.120233 | 0.117618 | 0.118422 | 0.117437 | 0.117811 | 0.117227 |
| Coast v2 | +60 | 0.152167 | 0.154471 | 0.154148 | 0.154524 | 0.154006 | 0.154588 | 0.154179 |
| Coast v2 | Mean | 0.120410 | 0.122462 | 0.121555 | 0.121983 | 0.121321 | 0.121700 | 0.121275 |
| Coast receipt | +15 | 0.042187 | 0.041731 | 0.041794 | 0.041724 | 0.041786 | 0.041758 | 0.041725 |
| Coast receipt | +30 | 0.051900 | 0.051534 | 0.051273 | 0.051120 | 0.051154 | 0.051024 | 0.050946 |
| Coast receipt | +60 | 0.071209 | 0.070532 | 0.070463 | 0.070523 | 0.070611 | 0.070448 | 0.070406 |
| Coast receipt | Mean | 0.055099 | 0.054599 | 0.054510 | 0.054456 | 0.054517 | 0.054410 | 0.054359 |

## Paired evidence

Each cell reports the change in Brier for dual and its 95% interval. The grid pooled and Coast v2 panels are the primary comparisons.

| Sample | Lead | Issues | Wet storms | Dual − served | Dual − refit | Dual − rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grid pooled | +15 | 3465 | 8 | -0.01683 [-0.02859, -0.00247] | +0.00110 [-0.00124, +0.00380] | -0.00028 [-0.00082, +0.00022] |
| Grid pooled | +30 | 3465 | 9 | -0.01097 [-0.01907, -0.00240] | -0.00132 [-0.00474, +0.00139] | -0.00070 [-0.00309, +0.00130] |
| Grid pooled | +60 | 3465 | 9 | -0.00914 [-0.01644, -0.00017] | -0.00226 [-0.00504, +0.00020] | -0.00226 [-0.00448, +0.00007] |
| Grid receipt | +15 | 799 | 2 | -0.01398 [-0.03531, +0.00080] | +0.00075 [-0.00113, +0.00273] | +0.00073 [-0.00037, +0.00209] |
| Grid receipt | +30 | 799 | 2 | -0.01607 [-0.03178, +0.00071] | -0.00193 [-0.00889, +0.00223] | -0.00043 [-0.00266, +0.00100] |
| Grid receipt | +60 | 796 | 3 | -0.00136 [-0.00393, +0.00010] | -0.00021 [-0.00422, +0.00262] | +0.00024 [-0.00366, +0.00335] |
| Coast v2 | +15 | 561 | 4 | +0.00066 [-0.00124, +0.00144] | -0.00027 [-0.00066, +0.00077] | -0.00058 [-0.00082, -0.00010] |
| Coast v2 | +30 | 561 | 4 | -0.00008 [-0.00427, +0.00467] | -0.00301 [-0.00475, +0.00014] | -0.00120 [-0.00321, +0.00040] |
| Coast v2 | +60 | 561 | 4 | +0.00201 [-0.00459, +0.00380] | -0.00029 [-0.00084, -0.00004] | -0.00034 [-0.00063, -0.00016] |
| Coast receipt | +15 | 1228 | 3 | -0.00046 [-0.00131, +0.00054] | -0.00001 [-0.00021, +0.00012] | +0.00000 [-0.00009, +0.00006] |
| Coast receipt | +30 | 1225 | 3 | -0.00095 [-0.00155, -0.00014] | -0.00059 [-0.00117, -0.00001] | -0.00017 [-0.00058, +0.00000] |
| Coast receipt | +60 | 1219 | 3 | -0.00080 [-0.00149, -0.00015] | -0.00013 [-0.00040, +0.00021] | -0.00012 [-0.00022, +0.00000] |

## Alerts

The first three score columns use precision / recall / F1. The final three columns count below-1% forecasts while it was raining, followed by the number that verified wet. The benchmark Coast F1 comparison uses the retrospective served threshold. All other panels use cutoffs fitted on earlier issues separately for each arm.

| Sample | Lead | Served | Rank | Dual | Served below 1% | Rank below 1% | Dual below 1% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Grid pooled | +15 | 0.818 / 0.608 / 0.698 | 0.729 / 0.781 / 0.754 | 0.669 / 0.796 / 0.727 | 86 / 22 | 12 / 2 | 10 / 1 |
| Grid pooled | +30 | 0.423 / 0.751 / 0.542 | 0.397 / 0.833 / 0.538 | 0.355 / 0.896 / 0.508 | 105 / 26 | 16 / 3 | 7 / 1 |
| Grid pooled | +60 | 0.320 / 0.315 / 0.318 | 0.289 / 0.529 / 0.374 | 0.300 / 0.608 / 0.402 | 105 / 38 | 3 / 0 | 0 / 0 |
| Grid receipt | +15 | 0.704 / 0.833 / 0.763 | 0.627 / 0.783 / 0.696 | 0.592 / 0.750 / 0.662 | 12 / 0 | 2 / 0 | 1 / 0 |
| Grid receipt | +30 | 0.480 / 0.774 / 0.593 | 0.456 / 0.839 / 0.591 | 0.431 / 0.952 / 0.593 | 19 / 6 | 3 / 1 | 2 / 1 |
| Grid receipt | +60 | 0.365 / 0.562 / 0.443 | 0.312 / 0.812 / 0.451 | 0.296 / 0.833 / 0.437 | 13 / 2 | 2 / 0 | 0 / 0 |
| Coast v2 | +15 | 0.816 / 0.613 / 0.700 | 0.820 / 0.599 / 0.692 | 0.820 / 0.599 / 0.692 | 0 / 0 | 0 / 0 | 0 / 0 |
| Coast v2 | +30 | 0.642 / 0.689 / 0.664 | 0.709 / 0.642 / 0.674 | 0.714 / 0.642 / 0.676 | 0 / 0 | 0 / 0 | 0 / 0 |
| Coast v2 | +60 | 0.527 / 0.523 / 0.525 | 0.584 / 0.437 / 0.500 | 0.580 / 0.430 / 0.494 | 0 / 0 | 0 / 0 | 0 / 0 |
| Coast receipt | +15 | 0.608 / 0.869 / 0.715 | 0.580 / 0.892 / 0.703 | 0.576 / 0.900 / 0.703 | 0 / 0 | 0 / 0 | 0 / 0 |
| Coast receipt | +30 | 0.655 / 0.700 / 0.677 | 0.611 / 0.785 / 0.687 | 0.607 / 0.808 / 0.693 | 0 / 0 | 0 / 0 | 0 / 0 |
| Coast receipt | +60 | 0.371 / 0.806 / 0.509 | 0.367 / 0.814 / 0.506 | 0.370 / 0.814 / 0.508 | 0 / 0 | 0 / 0 | 0 / 0 |

## Training sensitivity

Remove all pre-April 2, 2025 training rows from every refit. These numbers are mean Brier across leads.

| Panel | Refit | Rank | Dual |
| --- | ---: | ---: | ---: |
| Grid pooled | 0.038248 | 0.038461 | 0.036981 |
| Coast v2 | 0.122922 | 0.122428 | 0.121585 |
| Coast receipt | 0.054808 | 0.054733 | 0.054661 |

## What the replay measures

This retrospective test asks whether the [radar selection winner](selection.json) improves rain probabilities at one gauge. The [Phase 62 design](../62-radar-tracking/TRANSFER.md) fixes the training rows, inputs, receipt rules, labels, weights, controls and scoring. Every arm sees the same four scans ending ten minutes before issue. The learned trackers use no gauge observations. Each rain head uses complete gauge windows from two minutes before through two minutes after target. Now stays unchanged.

- **Regional.** Fit through December 2025. Choose F1 cutoffs from January through June 2026. Pool the later historical sample at its design weights and the December receipt sample at unit weight. Compare the served grid forecast at Coast, a motion-aware feature refit, and that refit with each tracker. Compare with the refit to isolate the effect of adding tracker features.
- **Coast.** Fit each radar head on 1,333 training issues. Blend 25% of its wet probability into 75% of the served motion forecast. Score all 561 v2-centered evaluation issues per lead. The served threshold gives a retrospective F1 diagnostic because its fit used later data. Choose separate cutoffs on these evaluation rows for the December receipt replay. In that replay keep the issued motion forecast whenever the exact four-scan sequence is unavailable.
- **Tracker features.** At each lead take the square roots of point and Gaussian neighborhood values for projected coverage and rank. Neural and smoothed arms replace both coverage values with continuous scores. Keep exact rank values from rank LK to avoid rounding effects. The FSS binary threshold never enters the rain fit. Use the original Phase 62 rank and combined outputs, pinned by file, transport and input hashes. Check every new rank coverage summary against those reference values within half a quantization step.
- **Timing.** Before April 2, 2025 UTC use rank LK for both neural arms. This avoids fitting rain heads on neural predictions informed by later scans. This warm-up covers 956 regional inputs and 684 Coast training issues. A secondary check removes all warm-up issues when fitting the rain heads and keeps the same test schedule. Radar selection used historical 2026 scans, including some rain training or cutoff dates. Treat this as model development.
- **Uncertainty.** Take paired differences in weighted Brier using 5,000 bootstrap samples of entire storm or day groups, seed 62. Negative differences favor the radar winner. The intervals describe a small set of previously inspected events and omit model selection uncertainty. The regional and Coast rows overlap, so their scores must stay separate.

The [results file](rain.json) records Brier, normalized five-class RPS, decision metrics and paired differences. Each `winner_minus_model` array holds the mean Brier difference and the lower and upper 95% limits. Each `below_one_percent` pair counts unweighted forecasts below 1% during observed rain and how many verified wet. The `continuing` and `cessation` values are Brier scores conditional on wet and dry target windows respectively, given rain at issue. The `post_warmup` block contains the sensitivity check.

## Reproduce

Use the tracked `arms.json` and `selection.json` from standalone selection. Set `BASE` to the original Phase 62 archive with the frozen `transfer/rank_pure.npz` and `transfer/lk_combined.npz` outputs. Set `DATA` to the parent directory of the verified `v2-centered` folder. Set `EVIDENCE` to the folder containing the [Phase 61 inputs](../62-radar-tracking/TRANSFER.md#reproduction). Keep input archives, private forecasts and derived patches outside Git.

```sh
s=research/63-learned-radar
out=.radar-week/63/rain
mkdir -p "$out"
uv run --locked python research/coast-transfer/panel59.py "$DATA/v2-centered" "$out/panel.npz" --workers 2
run_rain_study() {
  uv run --locked python "$s/rain_study.py" --input "$BASE" --output "$out" \
    --evidence "$EVIDENCE" --data "$DATA" "$@"
}
run_rain_study --extract
run_rain_study
uv run --locked python -m unittest discover -s "$s" -p test_rain_study.py
```
