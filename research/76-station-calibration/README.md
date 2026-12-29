# Station intensity calibration

**Recommend the 50/50 station calibration for promotion review. Keep v7 active pending approval.** The full correction lost on the frozen benchmark. The blend passed the official review pipeline and improved the later replay. It lowered error for rain outside a dry center minute, at the cost of higher error during actual Heavy or Violent rain.

[Scores, parameters and paired intervals](results.json) · [Benchmark contract](../coast-benchmark/DECISIONS.md) · [Follow-up](../../RESEARCH_TODO.md)

## What changed

The station expert supplies a probability of rain. A fixed distribution splits that probability among four wet classes at each future lead. Its original training rows required rain in the exact middle minute. For a five-minute target, a dry center can still leave four wet minutes.

The corrected fit accepts any positive depth in a complete five-minute window. Dry and incomplete windows contribute nothing. Training uses the same two historical calendars, supported scans, sampling weights and half-count smoothing as the incumbent.

| Training support | +15 | +30 | +60 |
|---|---:|---:|---:|
| Original wet center | 277 | 275 | 280 |
| Any rain, original availability rule | 516 | 491 | 467 |
| Any rain, five complete minutes | 519 | 494 | 470 |

The original sample also required ten surrounding minutes outside the five-minute target. The middle row holds this requirement fixed to isolate the wet-center rule. Removing the extra requirement admitted three additional wet examples per lead.

## Matched comparisons

The [v3-peak3 scorer](../coast-benchmark/rps_score.py) measures the strongest three-minute mean inside five complete minutes. It gives equal weight to Now, +15, +30 and +60. Lower RPS wins. Each model saw the same 561 frozen issues and 656 separate later issues. Only the frozen benchmark determines eligibility for review.

| Station labels and training rule | Frozen RPS | Change vs v7 | Later RPS | Change vs v7 |
|---|---:|---:|---:|---:|
| Total, wet center (v7) | 0.065349 | — | 0.023641 | — |
| Rate, wet center | 0.065557 | +0.32% | 0.023950 | +1.31% |
| Total, any rain, original availability | 0.065596 | +0.38% | **0.021911** | −7.31% |
| Rate, any rain, original availability | 0.065577 | +0.35% | 0.021921 | −7.27% |
| Total, any rain, five complete minutes | 0.065593 | +0.37% | 0.021913 | −7.31% |
| Rate, any rain, five complete minutes | 0.065572 | +0.34% | 0.021924 | −7.26% |
| **50/50 total blend** | **0.065070** | **−0.43%** | 0.022590 | −4.44% |

For the controlled eligibility change alone, total-label RPS worsened 0.38% on frozen issues and improved 7.31% later. Within rate labels the corresponding changes were 0.03% worse and 8.47% better. Changing availability had little effect. Training directly on rate labels showed no consistent advantage.

The v7 accumulation probabilities use the frozen training-only conversion to rates. The direct rate experiments change only the station's wet shares. The regional contribution retains its original translation. The [earlier study](../coast-benchmark/REPLAY.md) also changed regional parameters and Now. Its any-wet scores answer a different question.

## One fixed blend

After observing the opposing results, we tried one midpoint between v7's conditional shares and the corrected total-label fit on all complete windows. We used that same midpoint at all future leads. This is an exploratory comparison on reused observations. The stored `half_shares` specify one four-value distribution per lead in v7's native accumulation classes. The [replay](replay_station.py) can build a separate in-memory predictor with these parameters. The served model, station and regional rain probabilities, expert weights, inputs, five-minute interpolation and decision cutoffs are unchanged.

| Lead | Frozen v7 | Frozen blend | Later v7 | Later blend |
|---|---:|---:|---:|---:|
| Now | 0.056658 | 0.056658 | 0.017217 | 0.017217 |
| +15 | 0.056255 | 0.055183 | 0.022848 | 0.021033 |
| +30 | 0.067349 | 0.067508 | 0.026409 | 0.025206 |
| +60 | 0.081133 | 0.080931 | 0.028089 | 0.026904 |

Frozen +15 improved 1.91%, +30 regressed 0.24% and +60 improved 0.25%. Scoring the native total forecasts against observed totals also favored the blend by 0.26% frozen and 5.34% later. This checks sensitivity to the conversion. Compare only within each target.

## What users would notice

The time and probability of rain stay identical. Given rain, the forecast shifts toward lighter intensities. Across the three future leads, Moderate+ occurred in 14.97% of frozen windows. V7 predicted 17.69% on average, the blend 15.23% and the full total correction 12.77%. Later the observed frequency was 4.12%, against 9.01%, 7.77% and 6.54% respectively. All three overpredicted Moderate+ later.

| Observed future window | Frozen count | Blend RPS change | Later count | Blend RPS change |
|---|---:|---:|---:|---:|
| Dry | 1,247 | −11.76% | 1,800 | −11.12% |
| Rain outside a dry center | 230 | −3.92% | 87 | −8.70% |
| Wet center | 206 | +6.90% | 81 | +3.14% |
| Heavy or Violent, either center state | 113 | +8.97% | 25 | +6.90% |

The final row overlaps the two wet rows. It measures ordinal error conditional on observed heavy rain. It does not count missed alerts. Overall Heavy+ Brier improved from 0.054009 to 0.053721 frozen and 0.013240 to 0.011850 later. Lower error across all weather can coexist with worse predictions during actual downpours. The full total correction increased Heavy+ window RPS by 18.91% and 14.65% respectively.

## Uncertainty and decision

We resampled paired issue losses 10,000 times by archived storm and dry-day group. Four frozen groups and three later groups included wet future targets. The blend minus v7 RPS difference was −0.000279 with a 95% interval of [−0.000546, +0.000379] frozen and −0.001051 [−0.002052, −0.000025] later. Omitting frozen storm group 4 reversed the ranking (+0.000155). Every later storm omission still favored the blend. The intervals omit model selection uncertainty.

Only `station76_half` earned `pending_approval`. The decision pipeline refit diagnostic F1 cutoffs using later observations without applying them to v7. The score improvement supports a modest calibration adjustment. It does not demonstrate improved burst detection. Next test whether radar strength can inform the station's wet-class distribution, keeping one forecast and the same ranking rule.

## Reproduce

Use the verified matched Coast `coast-inputs.npz` panel from the v3 benchmark. Keep private inputs, submissions, review reports and archives outside Git. Run from the repository root with PANEL pointing at that file.

```sh
r=research/76-station-calibration
uv run --locked python research/coast-benchmark/freeze_rate.py "$PANEL"
uv run --locked python "$r/replay_station.py" "$PANEL" .radar-week/station76
cmp "$r/results.json" .radar-week/station76/results.json
uv run --locked python -m unittest discover -s "$r"
```

The replay checks the panel and historical archive digests, reconstructs the station contribution, checks the frozen incumbent and submits every variant through the same promotion code. Existing outputs must match byte for byte. Tests use tracked training observations and synthetic predictor inputs without the private panel.
