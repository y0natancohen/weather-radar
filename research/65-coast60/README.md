# Phase 65 · Matched Coast +60

Select a single forecast for the Coast gauge cell when both experts have the same issue. Give the [Phase 64 radar forecast](../64-regional/README.md) 26.42137976492278% and the [motion-corrected Coast expert](../coast-transfer/README.md) the rest. Mix all five class probabilities. Keep Now, +15, +30, other cells, unmatched issues and the original GFS input policy unchanged. A dedicated older-station predictor did not beat this blend in the initial comparison.

## Probability decision

Lower Brier wins. Rescore both forecasts on identical issues, using the five complete gauge increments centered on the target. The deployed control is the motion expert, which already beats the benchmark's bundled reference.

| Population | Issues | Motion +60 | Blend +60 |
|---|---:|---:|---:|
| Benchmark v2-centered, Nov 26–Dec 6 | 561 | .152167 | .150456 |
| Matched receipts, Dec 12–17 | 569 | .065779 | .063225 |
| Of those, from Dec 15 06:00 UTC | 276 | .105256 | .102081 |

The benchmark labels set the weight. Minimize squared error along the line from motion to radar by dividing the sum of (truth − motion) × (radar − motion) by the sum of (radar − motion)² and clipping to [0, 1]. The equal-lead Brier improved from .120410 to .119839 on this fit sample. The receipt replay used the fixed weight. Among 40 wet targets in its December 15–17 interval, 33 occurred on December 16 UTC. For the 29 onsets in that interval (dry Now, wet at +60), Brier worsened from .28050 to .31662. The storms informed prior experiments. These retrospective scores cannot establish gains across seasons or other locations.

The initial comparison had 561 complete receipt outcomes. The [regional archive](../64-regional/decision.json) supplied 37 more observed minutes for eight additional windows, including two wet ones. All 2,808 overlapping minutes agreed. We matched the receipt forecasts by issue, with the newest of four radar scans ten minutes old. We cannot reconstruct every direct station arrival time or infer how often the station reached publication.

## Rain decision

Refit the +60 rain signal on all 569 eligible paired forecasts including the dry gap. The exact F1 sweep groups ties and picks the higher cutoff on equal F1. Signal rain at or above 39.27509750748537%. Keep the probability intact. On these same rows the deployed 33.57% motion cutoff had 55 false alarms and 15 misses. The blend had 43 and 16, with F1 .5203 versus .4853. These counts describe the refit. The earlier-only threshold and split diagnostics in [the decision](decision.json) are separate. The +15 and +30 policies retain their full original Coast archives.

## Reproduce

Set V2 to the verified v2-centered directory. The first command reruns the regional forecast, scores both submissions and calls the Coast promotion pipeline. The second replays the thresholds from checked-in data in CI.

```sh
uv run --locked python research/65-coast60/decision65.py --freeze "$V2"
uv run --locked python research/65-coast60/decision65.py | cmp - research/unified/thresholds-v3.json
```
