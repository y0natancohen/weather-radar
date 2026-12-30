# Phase 64 regional rain decision

**Select the horizon-specific grid.** Mean Brier across future leads fell from 0.048762 to 0.035763 (26.7%). Keep the Phase 59 Now model, the motion-aware Coast expert and the standalone tracking champion. This decision concerns the regional grid and its use when Coast is unavailable. It does not establish a 26.7% gain for the entire phone forecast.

## What changed

The [previous experiments](../63-learned-radar/RAIN.md) informed the choice at each lead. We used the same training split, weights, four issue-time scans and five-class probability fit. The latest scan precedes issue by ten minutes. No future scans or gauge readings enter inference.

| Lead | Radar projection from latest scan | Selected fit |
|---|---:|---|
| +15 | 25 min | Refit using the target and issue-time projected fields |
| +30 | 40 min | Add local echo strength and point and neighborhood features from combined Lucas–Kanade motion |
| +60 | 70 min | Add local strength, motion-weighted neighborhoods and dual-flow neural coverage with rank-based motion |

The [serving code](../../serving/regional.py) produces a wet probability and four conditional intensity shares for each cell. It uses the continuous radar network output at +60. The standalone FSS threshold never binarizes the rain inputs.

## Paired evaluation

[Scores and counts](results.json) use complete minute totals from target −2 through +2. Each lead has 3,465 out-of-training test issues at the Coast gauge, including 796–799 receipt-time cases. We retained the historical sampling weights. Lower Brier wins. Differences are candidate minus previous, with 95% intervals from 5,000 paired storm/day bootstrap draws. The historical and receipt panels together cover only 8–9 storms per lead. We saw these outcomes during Phase 63 selection. These retrospective intervals do not account for model selection.

| Lead | Previous Brier | Selected Brier | Difference and interval | Previous precision / recall / F1 | Selected precision / recall / F1 |
|---|---:|---:|---|---|---|
| +15 | .044112 | .026187 | −.017925 [−.031309, −.002604] | .8179 / .6084 / .6977 | .7391 / .7537 / .7463 |
| +30 | .045059 | .033127 | −.011932 [−.020552, −.002141] | .4235 / .7507 / .5415 | .4164 / .8466 / .5583 |
| +60 | .057115 | .047974 | −.009141 [−.016436, −.000175] | .3199 / .3151 / .3175 | .3002 / .6079 / .4020 |

Those alerts use cutoffs fitted on validation alone. Recall rose and precision fell at all three leads. On receipt-time cases alone, Brier improved at each lead but F1 changed from .7634 to .7023 at +15, .5926 to .5934 at +30 and .4426 to .4372 at +60.

For [release decisions](decision.json) we then maximized weighted F1 on all 6,186 eligible out-of-training predictions per lead, including the 2,721 validation issues. The fitted cutoffs are 29.84%, 12.28% and 15.60%. Use the full-precision inclusive comparisons in [thresholds-v2.json](../unified/thresholds-v2.json). The refit counts measure fit on those same rows. The cutoff never changes the displayed probability.

## Spatial and station checks

- The [registered v2-centered replay](benchmark.json) ran the serving grid on 561 Coast issues, 1,683 paired forecasts. Regional fallback Brier fell from .192884 to .130804. All three leads improved. This snapshot set overlaps the regional analysis. It measures the grid at the station pixel without a matching station forecast.
- The [Coast benchmark](../coast-transfer/DECISION.md) retains the matched expert. Replaying its archived predictions reproduced its decision. Matching Coast issues keep their original conditional intensity shares too.
- [Bet Dagan](secondary.json) had only 46 eligible wet windows across 45 issues and 22 unique targets. Mean Brier fell from .726492 to .334691 and ranked probability score from .734536 to .493407. This sample cannot measure false positives or establish performance across the region. Compare future candidates on more sites with verified dry minutes.

## Reproduce

CI needs only the committed model and compact archives. Each archive stores issue times, sampling weights, five raw readings, split, model features and unrounded wet probabilities. The decision script checks the model digest, centered labels, both Brier scores and the fitted thresholds. It also rebuilds the unchanged Now and Coast decisions.

```sh
s=research/64-regional
uv run --locked python -m unittest discover -s "$s"
uv run --locked python "$s/decision.py" | cmp - research/unified/thresholds-v2.json
```

For the full replay first run the [Phase 63 transfer steps](../63-learned-radar/RAIN.md#reproduce). Keep BASE, DATA, EVIDENCE and out from those steps. Set GAUGES to the two verified station files' directory from the [spatial replay](../unified/SPATIAL.md).

```sh
uv run --locked python "$s/evaluate.py" --input "$BASE" --data "$DATA" \
  --evidence "$EVIDENCE" --output "$out" --panel "$out/panel.npz"
uv run --locked python "$s/benchmark_grid.py" "$DATA/v2-centered" --workers 4
uv run --locked python "$s/secondary.py" "$DATA/v2-centered" "$GAUGES"
```

For a new fit, run evaluate.py with --write, then decision.py with --freeze "$out" to regenerate the archives and decision receipt. Review every changed score and regenerate both spatial checks. Keep the private evidence and radar patches outside Git.
