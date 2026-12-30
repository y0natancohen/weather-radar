# Does echo strength add information to Phase 51?

## Design fixed before running the transfer comparison

Fit a penalized logistic correction with the log-odds of the **frozen Phase 51** forecast as an offset. Pool the three future leads. Use penalty 8, as in the original auxiliary fit. All corrections use the same unweighted binary labels from the verified `v2-centered` training set. No current or future verifying rain is an input to the correction.

The primary candidate, `joint_contrasts`, uses two differences at the forecast location. Subtract projected coverage from projected rank divided by five, and subtract projected coverage from projected persistence. Rank five is the strong-echo diagnostic used in Phase 57. Persistence measures the previous scan transported to the forecast location. The differences test whether an echo is stronger or longer-lived than its projected footprint suggests. Add those same differences from the Now projection with their own coefficients. Scale future features by 15 / lead in minutes and scale Now features by 0.5 to the power of lead / 15. This tests a specific hypothesis that local conditions lose relevance faster than the advected echo. Avoid an intercept so regions with zero radar evidence receive exactly the original probabilities.

Compare recalibration alone, projected coverage alone, rank contrast alone, persistence contrast alone, both projected contrasts, the Now contrasts alone, joint contrasts, joint contrasts without decay, and the raw projected and Now feature triplets. Also report a restricted +15 correction that preserves the other two leads. The raw triplets use square-root coverage, rank divided by five and persistence. Fit no combination weights from the evaluation period. The final benchmark verdict uses the official scorer and all three leads. All variants are exploratory. Evaluate two chronological training blocks separated at November 1, 2025 UTC, before refitting on all training dates. The blocks diagnose sensitivity to a different wet season. The base models may have seen historical training cases, so this internal check cannot certify out-of-sample performance.

Report matched Brier scores, wet and dry error, and uncertainty from resampling paired UTC issue dates. These dates overlap previous research. A lower retrospective score qualifies a binary candidate for [promotion review](../coast-benchmark/DECISIONS.md). Activation requires a separate decision.

## Mechanism checks defined after the first comparison

To isolate why the primary fit regressed, intervene on the fixed linear predictor, holding its four fitted coefficients and all other columns constant. Remove both rank columns, remove both persistence columns, remove projected terms, or remove Now terms. Then remove downward rank corrections by retaining only positive rank contrasts. Finally test the cut at projected rank five used in the original Phase 57 diagnostic. Keep every evaluation row. These follow-up checks reuse the evaluation weather and cannot establish a new winner. They identify mechanisms for later testing.

## Results

**Retain Phase 51.** The primary correction scored 0.122146 against the incumbent's 0.121991 on 1,683 matched cases. The paired 95% interval for candidate minus incumbent was −0.000198 to +0.000531, using 5,000 resamples of nine UTC issue dates. Four dates favored the candidate. Leaving out a single date can reverse the aggregate ranking. This panel supports no precise estimate across future storms.

| Correction | Earlier training holdout | +15 | +30 | +60 | Eval mean |
|---|---:|---:|---:|---:|---:|
| Phase 51 | 0.016948 | 0.094463 | 0.118488 | 0.153021 | 0.121991 |
| Calibration only | 0.015915 | 0.098683 | 0.125994 | 0.172376 | 0.132351 |
| Projected coverage | 0.016729 | 0.094375 | 0.118862 | 0.153722 | 0.122320 |
| Projected rank contrast | 0.016800 | 0.094652 | 0.118867 | 0.153109 | 0.122209 |
| Projected persistence contrast | 0.016950 | 0.094498 | 0.118325 | 0.153048 | 0.121957 |
| Both projected contrasts | 0.016801 | 0.094673 | 0.118675 | 0.153139 | 0.122162 |
| Both Now contrasts | 0.016936 | 0.094376 | 0.118512 | 0.153030 | 0.121972 |
| Joint contrasts, primary | 0.016790 | 0.094595 | 0.118697 | 0.153148 | 0.122146 |
| Joint without decay | 0.016466 | 0.094528 | 0.119459 | 0.154369 | 0.122785 |
| Raw triplets | 0.016746 | 0.094460 | 0.118631 | 0.153905 | 0.122332 |
| Joint at +15 only | 0.016898 | 0.094496 | 0.118488 | 0.153021 | 0.122002 |

The training holdout has 77 wet outcomes in 1,854 rows. A calibration adjustment that helped most on this holdout hurt most on the receipt replay. Phase 51 gave a mean 7.09% probability on training cases with 3.60% wet outcomes. The corresponding evaluation numbers were 25.95% predicted and 25.91% wet. The joint correction decreased dry Brier from 0.05977 to 0.05821 and increased wet Brier from 0.29995 to 0.30500. At a 50% threshold this saved two false alarms and lost four detections.

The two small positive results merit caution. The persistence term gained 0.028% overall and the Now terms gained 0.015%. Each date-resampled interval includes zero. Now terms alone improved +15 by 0.092% at a cost to both later leads. None of the 1,683 Now-only corrections changed a probability by a full percentage point.

## Where the adjustment fails

The largest fitted weight (+0.555) multiplies projected rank / 5 minus coverage. This can penalize broad but weak echoes. As an exploratory diagnostic, consider a contrast below −0.20. On 88 such training rows Phase 51 predicted 51.2% rain and 37.5% were wet. On 159 evaluation rows it predicted 62.8% and 67.3% were wet. The useful direction of correction reversed in this slice.

| Intervention with the same fitted weights | Brier |
|---|---:|
| Retain all terms | 0.122146 |
| Remove rank | 0.121941 |
| Remove persistence | 0.122206 |
| Remove projected terms | 0.121973 |
| Remove Now terms | 0.122161 |
| Allow only positive rank contrasts | 0.121923 |
| Allow rank contrasts only when the corresponding echo rank is at least five | 0.121905 |

The rank-five rule had a 95% paired date interval of −0.000260 to +0.000112. It changed neither detections nor false alarms at 50% compared with Phase 51. The 0.071% aggregate improvement is exploratory. New storms would need to confirm whether a strong echo is useful once coverage, gauges and other inputs already inform the incumbent.

The examples below show the largest +15 squared-error improvements and regressions within each outcome class. Times are UTC on the issue date in 2026. The Now column is the Phase 57 estimate for issue time. The other probabilities target 15 minutes later. Only the projected and Now fields entered the residual, with Phase 51 as the offset.

| Issue | Now | Projected coverage | Projected rank | Phase 51 | Joint | Rank-five rule | Actual +15 |
|---|---:|---:|---:|---:|---:|---:|---|
| Dec 6 18:30 | 0.5% | 82% | 6.32 | 70.5% | 75.0% | 75.0% | Wet |
| Dec 3 04:15 | 2.9% | 65% | 1.22 | 57.8% | 51.8% | 57.4% | Wet |
| Dec 4 08:40 | 69.2% | 56% | 1.13 | 75.2% | 72.2% | 75.9% | Dry |
| Dec 3 05:30 | 0.5% | 73% | 5.84 | 73.8% | 78.1% | 78.1% | Dry |

## Reproduce

Build the shared panel with `panel59.py`. Run from the repository root with the verified benchmark directory in `DATASET` and the generated panel path in `PANEL`.

```sh
uv run --locked python research/coast-transfer/transfer.py --dataset "$DATASET" --panel "$PANEL" --predictions "$PREDICTIONS"
uv run --locked python research/coast-benchmark/score.py --data "$(dirname "$DATASET")" --version v2-centered --candidate "$PREDICTIONS"
```

The script checks the registered training and scoring keys, reads labels directly from the benchmark, verifies the replayed incumbent, and uses the official Brier function. It writes the primary predictions to the chosen path. [Weights, diagnostics and scores](transfer.json)
