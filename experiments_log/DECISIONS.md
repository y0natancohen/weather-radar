# DECISIONS — master ledger (one line per decision, newest last)

| id | date | program | decision | evidence |
|---|---|---|---|---|
| 01 | 2026-12-07 | Tel Aviv radar | Locked geographic weighting, 12 weeks, two model rounds and one final comparison before viewing scores. | [Registration](01-tel-aviv/STEERING.md) |
| 02 | 2026-12-07 | Tel Aviv radar | Retained binary three-frame motion as the development parent. A fourth frame and intensity ranks failed to improve the primary score. | [Motion scores](../research/01-results/01-development-motion.json) |
| 03 | 2026-12-07 | Tel Aviv radar | Selected two-pixel Gaussian smoothing with the 0.35 decision threshold for the single blind comparison. | [Locked finalist](../research/01-results/locked-finalist.json) |
| 04 | 2026-12-07 | Tel Aviv radar | HOLD. The candidate cleared the score and uncertainty bars. Only 522 of 670 final-period starts had every required supported image, below the 536 required. Retain the incumbent. | [Blind verdict](../research/01-results/verdict.json) |
| 05 | 2026-12-07 | Tel Aviv radar | Owner approved operational promotion of lk:2:0.35. Keep paired previous-model predictions for prospective scoring. | [Historical verdict](../research/01-results/verdict.json) |
| 06 | 2026-12-07 | Adaptive radar forecasts | HOLD for the narrower growth adjustment. Selection gain +0.0058 and incomplete February 2026 coverage. | [Decision](../research/02-results/verdict.json) |
| 07 | 2026-12-07 | Geographic calibration | HOLD. Two-zone probability reliability worsened in both independent windows; a fixed displacement also reversed on selection. | [Probability evidence](../research/03-calibration/README.md) |
| 08 | 2026-12-07 | Spatial smoothing | HOLD. A wider footprint won selection and lost on independent January 2025 dates. | [Decision](../research/03-multiscale/verdict.json) |
| 09 | 2026-12-07 | Bounded smoothing and storm growth | Strongest research candidate. HOLD for live promotion. Independent 15-minute gain +0.0120, paired 95% range −0.0027 to +0.0414. | [Full study](04-final/RESULTS.md) |
| 10 | 2026-12-07 | Sequential pixel errors | HOLD. Eight sequential corrections and one learned challenger. Retained three development corrections; the chain missed the independent 15-minute gate and the previous research winner. | [Results](05-sequence/RESULTS.md) |
| 11 | 2026-12-07 | Multi-source and window forecasts | HOLD for operational replacement. Keep radar-only research leader. Evaluate the rain-window alert and pooled ground probabilities as distinct outputs. | [Two independent panels and ground verification](06-fusion/RESULTS.md) |
| 12 | 2026-12-07 | Exact-minute ground probabilities | Confirmed the lead-calibrated growth model at +15 versus the calibrated live reference. Off-grid refit remains secondary and has inconclusive separate-date evidence. | [Evaluation, transfer and timing studies](07-point/RESULTS.md) |
| 13 | 2026-12-07 | Probability recalibration | HOLD. The selected beta blend gained 0.64% on selection but failed the two-period transfer gate. Calibrated growth remains the research champion. | [Evidence](08-point/RESULTS.md) |
| 14 | 2026-12-08 | Five-class +15-minute rain intensity | Owner designated calibrated radar growth with fixed wet-intensity shares as the official champion. The radar-and-gauge challenger continues in the paired forward test. | [Storm comparison](../research/37-transitions/RESULTS.md) |
| 15 | 2026-12-08 | Uncertain active weather | HOLD. The neighborhood correction improved wet error but worsened dry breaks; the existing radar-and-gauge model retained the best selection score. | [Disagreement trial](../research/39-ambiguity/RESULTS.md) |
