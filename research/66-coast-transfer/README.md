# Phase 66 · Does the +60 blend help at shorter leads?

**Select the 43.07% regional blend at +30.** Keep v3's +60, Now, +15, GFS policy and availability rules fixed. At the matched Coast cell, a +30 blend of 56.93% motion and 43.07% regional radar lowered Brier by 5.23% on 569 issues with timely radar receipts and by 8.30% on the 276 of those issues from December 15 at 06:00 UTC. Halving the fitted radar weight to 21.53% gave smaller gains but held up better when refitting across historical days. The [release decision](#release-decision) adds later verified issues for the rain cutoff.

## What helped at +60

We replayed the [approved model](../65-coast60/README.md) and removed each component separately. On the same 569 issues, motion alone scored .065779 and Phase 64 radar alone scored .065811. The blend scored .063225. For the squared error of a weighted average, the exact gain over the weighted average of the two errors is w(1−w) times the squared difference between predictions. This term saved .002563 Brier. The weighted difference in standalone scores cost .000009. The experts made different errors. Switching to radar alone would have given up the gain.

| Conditions at issue and +60 | Windows | Blend minus motion Brier |
|---|---:|---:|
| Both dry | 477 | −.004171 |
| Rain stopped | 44 | −.002682 |
| Rain continued | 13 | −.039889 |
| Rain began | 35 | +.033510 |

The numerous dry windows contributed the most total improvement. Continuing rain improved per window, but onset deteriorated and aggregate error on wet targets increased. The F1 cutoff only affects the rain signal. It cannot account for the probability gain. This comparison isolates combining the two forecasts. It cannot attribute the gain to a particular radar feature or input source.

## +30 on top of v3

Lower is better. Use each matched issue once in the [Coast history](../coast-history/README.md). For this historical decision the 561 v2-centered issues from November 26 through December 6 set the weights. Of the December 12–17 logged issues, 569 met the strict radar timing rule. The last 276 qualify for the earlier-fit decision check after the dry gap. Each diagnostic includes dry periods.

| Matched +30 | Fit Brier | Timely radar, 569 | From Dec 15, 276 | Intensity RPS, 569 |
|---|---:|---:|---:|---:|
| v3 motion | .117306 | .058409 | .074075 | .045313 |
| Regional alone | .120181 | .055243 | .065591 | .036291 |
| Copy +60 weight, 26.42% | .114033 | .056231 | .069856 | .041234 |
| Fit +30 weight, 43.07% | .113459 | .055354 | .067927 | .039289 |
| Half of +30 fit, 21.53% | .114420 | .056561 | .070529 | .041896 |
| Radar drier 40.73%, wetter 100% | .113135 | .055742 | .068803 | .038728 |

The two-weight rule minimized fit error. Among issues with timely radar receipts, regional alone had the lowest error overall and the single weight led among blends. Changing only +30 to that blend lowered the equal-lead mean across +15, +30 and +60 from .054548 to .053529 on the 569 issues. The historical mean went from .119839 to .118557 on the weight-fitting data.

At +30, the fitted blend helped most when rain stopped (31 windows, −.04212) and during dry-to-dry windows (476, −.00227). It lost on onset (36, +.00182) and continuing rain (26, +.02236). It lowered the mean forecast from 14.23% to 12.71% against 10.90% wet outcomes. The two wet storms supplied 18 and 44 wet targets. Wet-target Brier changed by −.00601 and +.01716 respectively. At separate earlier-only F1 cutoffs the 276 qualifying rows had 76 false alarms versus 73 for motion and no misses for either. These cutoffs are diagnostics. A release needs its own calibration.

Across six UTC issue dates, the paired 95% day-bootstrap interval for the +30 fitted change was [−.00697, −.00035]. One storm supplied all 44 wet subset targets. We also refit while omitting each of nine historical issue dates and excluding six hours plus 62 minutes around each day. The fitted weight ranged from 25.8% to 69.4%. Pooled held-day Brier changed by +.000222 versus motion. After seeing this instability we tested half the fitted weight. Its held-day change was −.001025 and its receipt change was −.001848 (3.16% better). This is a retrospective sensitivity check. It cannot establish a unique optimum.

## Exploratory +50 and the existing +15

Production has no +50 lead. Approximate it with one third of the same issue's +30 probability and two thirds of its +60 probability. Compare this v3 interpolation with the identical interpolation after changing only +30. Verify against actual centered +50 outcomes. Of the 569 matched forecasts, two lacked complete +50 readings. The 567 complete targets included 47 wet windows. The 43.07% +30 blend lowered interpolated +50 Brier from .059098 to .058451 (1.09%) and from .088741 to .086532 on the 274 complete targets from December 15 at 06:00 UTC. Its paired interval [−.00299, +.00118] spans zero.

The v2-centered scorer has no +50 lead. For 467 weight-fitting issues, a row issued ten minutes earlier has a verified +60 label at exactly the desired +50 target. We used that label with the current issue's inputs only. The same interpolation change lost on this sample (.157790 → .158716). Directly fitting a blend of the two interpolated experts also gave mixed results. Keep +50 exploratory.

At +15 the 26.42% radar weight lowered receipt-time error (.042009 → .041096) but raised fit error (.091757 → .092880). The separately fitted radar weight was only 0.69% and had a held-day loss of +.001584. Keep +15 unchanged.

## Release decision

The owner approved the single fitted weight. At matched Coast +30, mix all five probability masses with regional weight 0.43068643150024627. The [promotion replay](decision66.py) reproduces the v3 benchmark at .119839 and scores v4 at .118557. Those scores describe the same rows used to estimate the weights. The receipt checks above also informed selection.

The [supplement](coast-20261218.json.gz) adds 67 matched v2 and v3 archive issues from December 17 at 19:40 UTC through December 18 at 04:10 UTC. Each row holds the issue epoch, v3-equivalent future probabilities at the public gauge, same-issue Phase 64 +30 probability and gauge readings for minutes 28–32. For v2 we reconstructed the v3 +60 blend. Ten incomplete windows remain unknown. All 57 additional complete windows were dry.

On all 626 complete windows, +30 Brier fell from .053167 to .050341. The half-weight alternative scored .051460. Refitting the inclusive F1 cutoff for each blend gave 44.31% for half weight and 45.22% for full weight. Both fits gave 26 false alarms and 16 misses. The previous v3 cutoff gave 33 false alarms and 15 misses. These are calibration results. The [decision](decision.json) separates the earlier-only cutoff from the release refit. All other leads and locations keep their previous thresholds.

## Reproduce

The historical baseline was v3 at `ee2acb4`. In the current tree, the first two commands regenerate evidence and require a clean, isolated checkout. The last two use only committed data. Set V2 to the verified v2-centered directory.

```sh
uv run --locked python research/66-coast-transfer/transfer66.py "$V2"
uv run --locked python research/66-coast-transfer/decision66.py --freeze "$V2"
uv run --locked python research/66-coast-transfer/decision66.py | cmp - research/unified/thresholds-v4.json
uv run --locked python -m unittest discover -s research/66-coast-transfer
```

[Replay code](transfer66.py) · [Full results](results.json) · [Tests](test_transfer66.py)

Fit each weight by minimizing squared error on the 561 weight-fitting rows, constrained to [0, 1]. For the direction rule, split by which expert predicts more rain. At the existing leads, mix all five class masses and compute RPS over four cumulative probabilities. Reproduce v3 before testing alternatives. Match issue times, require the verified Phase 64 receipt archives, reject conflicting readings and use five complete increments centered on each target. Preserve the original dry separation for diagnostic thresholds. Resample UTC dates in pairs 5,000 times. The intervals omit model selection uncertainty. The same Coast history has been inspected repeatedly and cannot establish performance outside the matched Coast cell. The offline study makes no change to the release configuration.
