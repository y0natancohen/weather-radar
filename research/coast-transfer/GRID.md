# Spatial averaging on the radar grid

## Test fixed before this comparison

Use Phase 57 for Now and each selected Phase 58 model at future leads. Apply the model independently to each location, including that location's Now inputs for +15 and +60. Compare center predictions with Gaussian weighted means over the projected 25 × 25 pixels, using the same position uncertainty as the [motion test](MOTION.md). The standard deviations are 1, 2.5, 4 and 7 pixels in order of lead.

For the future leads only, compare both versions as replacements for Phase 51 and as direct convex blends. Test an equal split and a single shared radar fraction minimizing Brier on all training rows, clipped to [0, 1]. Compare against the frozen Coast benchmark. Keep Now separate. All estimates use this same retrospective panel. Inputs to the blends are frozen, but their earlier training periods may overlap the blend training period. This exercise cannot establish fresh out-of-sample gains.

## What transfers

Averaging reduced **radar-only** Brier at every lead. For Now, it improved both wet and dry scores while preserving the counts of detections (78 of 142 wet) and false alarms (18 of 419 dry) above 50%. The future average improved wet and dry scores too, but the average still missed 72 more wet cases than Phase 51. Each model uses the same 561 Coast issues. Future means include all 1,683 verified forecasts, excluding Now.

| Radar only | Now | +15 | +30 | +60 | Future mean |
|---|---:|---:|---:|---:|---:|
| Center | 0.120407 | 0.108505 | 0.134771 | 0.181264 | 0.141513 |
| Average | 0.117599 | 0.101846 | 0.129709 | 0.169102 | 0.133552 |

The 95% intervals for average minus center are −0.004376 to −0.001102 at Now and −0.011662 to −0.002875 for the future mean. These use 5,000 paired draws of nine UTC issue dates. A storm can cover several dates. These retrospective intervals ignore the repeated comparisons on this archive.

## Combining the grid with the champion

Both blends fitted on the 3,999 training rows gave the radar forecast over half the weight. Both lost on all future leads. The equal blend using the neighborhood improved +15 by 2.14% and lost at longer leads. That motivated **exploratory follow-ups** with the 25% blend fraction from Phase 49 and separate rules by lead. “Unit” applies the [fixed spatial correction](MOTION.md) to Phase 51 log odds at +30 and +60. All other blends average probabilities with Phase 51.

| Grid share | +15 | +30 | +60 | Mean | Hits / 436 | False alarms / 1,247 |
|---|---:|---:|---:|---:|---:|---:|
| Phase 51 alone | 0.094463 | 0.118488 | 0.153021 | 0.121991 | 236 | 84 |
| Center 50% | 0.094614 | 0.121314 | 0.161763 | 0.125897 | 200 | 54 |
| Center fitted 58.08% | 0.095928 | 0.122769 | 0.164186 | 0.127627 | 193 | 51 |
| Average 50% | 0.092445 | 0.118862 | 0.156372 | 0.122560 | 203 | 50 |
| Average fitted 69.65% | 0.094778 | 0.121876 | 0.160257 | 0.125637 | 187 | 41 |
| Center 25% | 0.092821 | 0.118572 | 0.156047 | 0.122480 | 217 | 58 |
| Average 25% | 0.092026 | 0.117366 | 0.153524 | 0.120972 | 221 | 56 |
| Average 50% at +15 only | 0.092445 | 0.118488 | 0.153021 | 0.121318 | 228 | 79 |
| Average 50% at +15, unit later | 0.092445 | 0.117313 | 0.152176 | 0.120644 | 229 | 74 |
| Average 25% at +15, unit later | 0.092026 | 0.117313 | 0.152176 | **0.120505** | 232 | 74 |

At +15, 25% center alone gained 0.001642 against Phase 51. Averaging contributed another 0.000795 at the same weight. Dry Brier fell from 0.05493 to 0.04424 with the averaged blend, but wet Brier rose from 0.21683 to 0.23991. It saved five false alarms and lost five detections. The combined rule with unit correction later improved six dates and remained better after removing any one date. Its paired 95% Brier difference interval (−0.003267 to +0.000429) includes zero. The combined rule qualifies for promotion review by Brier. The fixed unit rule preserved more detections at the historical diagnostic cutoff.

At +15, the largest gain came from the December 2 05:15 UTC issue. Phase 51 predicted 86.0% and the grid average predicted 25.9%. The quarter blend lowered the forecast to 71.0%. The gauge stayed dry. The largest loss came on December 4 at 05:20 UTC. The same blend lowered 34.1% to 26.7% when the gauge recorded rain. Neither change flipped the decision above 50%.

Run `uv run --locked python research/coast-transfer/gridblur.py "$DATASET" "$PANEL" "$PREDICTIONS"` from the repository root. [All paired scores](gridblur.json) use the official Brier function and the centered target. The script checks the center of every reconstructed grid against the shared panel and checks every evaluation key and Phase 51 probability against the frozen benchmark.
