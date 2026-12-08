# Tel Aviv rain forecasts after nine experiments

**Decision.** Keep the live model and the previous research champion. Three corrections improved development performance: intensity within the incoming rain band, earlier arrival at its leading edge, and earlier clearing of its tail when a previous scan confirmed weakening. They improved selection and the independent 30-minute forecast. At 15 minutes the previous research model had a small advantage on the independent winter.

## What the wrong pixels showed

The eight examples in the [visual sequence atlas](../../research/05-sequence/atlas/error-atlas.png) show the same pixel before, during and after the forecast, together with what the model predicted at +15 minutes. Development contained 543 complete starts. Among the previous best model's 1,318 missed wet pixels in central Tel Aviv, 501 were dry both five minutes before and fifteen minutes after the target. Among 2,714 false alerts, 462 were dry at the target between two wet scans. The history includes all errors. Individually selected image patches illustrate mechanisms but cannot establish their frequency. [Sequence counts and selection method](../../research/05-sequence/atlas/README.md)

## Iterative development

Each row compares the best tested version with the previously retained parent at 15 minutes on the same 543 starts. Eight sequential rounds recomputed error histories after each decision. A ninth learned model was evaluated separately against the frozen program-04 parent with held-out date blocks. Development gains do not establish generalization.

| Round | Change | Weighted CSI change | Decision |
|---:|---|---:|---|
| 1 | Adjust for upstream echo intensity | +.00317 | Keep |
| 2 | Sharpen narrow rain cores | −.00125 | Reject |
| 3 | Advance only the approaching edge | +.00143 | Keep |
| 4 | Clear every departing edge sooner | +.00637 | Reject; first fortnight lost .00926 |
| 5 | Clear departing edges only when already fading upstream | +.00629 | Keep |
| 6 | Add fixed-pixel rain persistence for slow storms | +.00008 | Reject |
| 7 | Preserve small dry gaps within rain bands | −.00117 | Reject |
| 8 | Expand only the growing fringe of a band | +.00030 | Reject |
| 9 | Learn a correction from sequence features | −.00235 | Reject, nested out-of-fold comparison |

The three retained changes increased development CSI from .6422 to .6531. On the next 580 selection starts they increased it from .5626 to .5665. Only this chain advanced. The independent period had 191 of 223 six-hourly starts with complete scans (85.7%) and 15 wet central days across 8 weeks. The original model, prior challenger and new sequence model used identical observations within each comparison.

| Minutes after scan | Live | Previous research | New sequence model |
|---:|---:|---:|---:|
| 5 | .6880 | .6880 | .6880 |
| 10 | .6112 | .6112 | .6112 |
| 15 | .5666 | .5794 | .5786 |
| 20 | .5327 | .5683 | .5692 |
| 25 | .4366 | .4748 | .4808 |
| 30 | .3844 | .4142 | .4245 |
| 60 | .2216 | .2490 | .2488 |

The 20/25-minute rows use their own 182/188 eligible starts. On the primary 15-minute endpoint, the new model gained .0120 versus live (paired 95% interval −.0051 to +.0308) and lost .00075 versus the previous research model (−.01086 to +.00826). Central false alarms fell from 575 to 557 versus the previous model, while misses rose from 158 to 176. The home pixel had only three wet observations at this horizon. The live and previous models detected all three; the new model detected two. The 30-minute gain versus the previous research model was .0103, a secondary result. Longer-term validation needs ground observations and independent storm episodes.

[Locked specification](../../research/05-sequence/locked.json) · [Rounds and errors](../../research/05-sequence/rounds) · [Learned model](../../research/05-sequence/learned/README.md) · [Decision and confidence intervals](../../research/05-sequence/verdict.json)
