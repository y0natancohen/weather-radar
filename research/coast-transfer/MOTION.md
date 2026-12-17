# Displacement and timing experiment

## Rule recorded before running the comparison

The latest available radar frame is ten minutes old. The +15, +30 and +60 forecasts propagate its echoes for 25, 40 and 70 minutes. A speed error of one meter per second gives approximately 2.5, 4 and 7 radar pixels of position error by those target times at Coast (about 0.61 km per pixel). Treat that error scale as a hypothesis.

Apply the frozen Phase 57 wet-probability mapping at each pixel in the projected 25 × 25 patch. The primary signal is the mean probability under a centered Gaussian with that lead-specific width, minus the probability at the center. This tests whether the forecast should move toward the surrounding echoes when the projected rain is on an edge. Estimate one shared coefficient on this signal using the fixed Phase 51 log-odds as an offset on all 3,999 training rows. Penalize half the squared coefficient. Keep an uninformative flat patch exactly at the incumbent probability. Use equal weights and score all 1,683 benchmark evaluation rows.

Prespecified diagnostics use the same penalty. Compare a Gaussian coverage difference, a radial difference computed from Phase 57 with echo rank or persistence removed, and a timing perturbation replacing the center with the average one radar step along and against motion. Fit a signed timing shift and a joint model using spatial and timing differences to check directional effects. Also check one fixed unit coefficient on the primary signal. Use the entire evaluation population and report all variants. No variant selection or tuning on the evaluation outcomes.

The experiment reuses the deployed Phase 51 predictor as a fixed component. Earlier fitting and model-selection work has touched some weather periods in this archive. This is retrospective evidence.

## Results on the five-minute benchmark

The primary spatial correction improved all three leads. The strongest two diagnostic results came from smoothing projected coverage directly and applying the Phase 57 spatial difference with a fixed coefficient of one. Using a single signed shift in time worsened all three leads. This supports **accounting for uncertain echo position**. The historical test cannot identify an actual motion error for each cell or storm.

| Correction to Phase 51 | +15 | +30 | +60 | Equal-lead Brier | Wet detections / 436 | Dry false alarms / 1,247 |
|---|---:|---:|---:|---:|---:|---:|
| Phase 51 alone | 0.094463 | 0.118488 | 0.153021 | 0.121991 | 236 | 84 |
| **Phase 57 spatial difference, fitted** | 0.094371 | 0.118112 | 0.152722 | 0.121735 | 236 | 82 |
| Projected coverage difference | 0.094113 | 0.117686 | 0.151857 | 0.121219 | 234 | 78 |
| Phase 57 spatial difference, fixed unit slope | 0.094173 | 0.117313 | 0.152176 | 0.121221 | 237 | 79 |
| Phase 57 with rank zeroed | 0.094262 | 0.117754 | 0.152452 | 0.121490 | 236 | 81 |
| Phase 57 with persistence zeroed | 0.094312 | 0.117957 | 0.152632 | 0.121634 | 236 | 81 |
| Mean of earlier and later locations | 0.094108 | 0.118197 | 0.152878 | 0.121727 | 235 | 84 |
| Signed timing shift | 0.094771 | 0.118927 | 0.153196 | 0.122298 | 235 | 83 |
| Spatial and both timing terms | 0.094385 | 0.118393 | 0.152855 | 0.121878 | 235 | 83 |

Detections and false alarms use a strict probability threshold above 50%. Zeroing an input here affects only the new contrast term. The full Phase 51 forecast still uses its own input vector. The coverage diagnostic gains 0.63% overall and trades six fewer false alarms for two additional misses. The fixed unit slope gains 0.63% with five fewer false alarms and one extra detection. Their Brier difference of 0.000002 is too small to distinguish these two options reliably on this sample.

### Sensitivity to specific dates

The following intervals use 5,000 paired bootstrap draws of the nine UTC issue dates. Positive gain means lower error than Phase 51. The final column drops each date in turn and recomputes the gain on all other rows. Each of these corrections improved five of the nine dates.

| Correction | Brier gain | Paired 95% gain interval | Drop-one-date gain range |
|---|---:|---:|---:|
| Primary fitted | 0.000256 | 0.000109 to 0.000394 | 0.000206 to 0.000287 |
| Projected coverage | 0.000772 | 0.000325 to 0.001186 | 0.000628 to 0.000878 |
| Fixed unit slope | 0.000770 | 0.000335 to 0.001207 | 0.000610 to 0.000856 |

As a follow-up sensitivity check, fitting the Phase 57 spatial slope separately before and from November 1, 2025 UTC yielded +0.518 and −0.182. The full training slope was +0.304. The corresponding coverage slopes were +0.840, +0.124 and +0.857. The sign reversal and the small number of evaluation dates favor checking the fixed unit and coverage rules on the later receipt archive. These intervals measure uncertainty within this archive. They do not adjust for testing multiple variants or repeated use of these dates.

### What changed in individual forecasts

At +15 on December 3, the two largest changes in squared error for the primary rule illustrate its trade-off. Times below are UTC.

* At 05:30 the projected pixel mapped to 77.5% rain under Phase 57. The neighborhood averaged 63.4%. The correction lowered Phase 51 from 73.8% to 72.9%. The target was dry, so the error decreased slightly even though the forecast still crossed the false-alarm threshold.
* At 06:45 the same contrast went from 47.4% at the center to 39.3% around it. The correction lowered Phase 51 from 57.0% to 56.4%. This time the gauge confirmed rain and the lower probability hurt.

The adjustment is deliberately small. At +60 on December 2, 05:40, the projected center was 74.0% and its surroundings averaged 31.3%. The model reduced the probability from 77.0% to 74.6%. The target was dry. The method mitigates some overconfidence but leaves large errors in individual events.

### Reproduction

Use the panel from `panel59.py`. Pass a disposable CSV path for scoring. The command runs the official benchmark scorer on every correction, leaves the primary predictions in the CSV and writes [the paired results](motion.json).

```sh
uv run --locked python research/coast-transfer/motion.py "$DATASET" "$PANEL" "$PREDICTIONS"
```
