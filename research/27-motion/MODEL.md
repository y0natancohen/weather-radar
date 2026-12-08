# Can uncertain offshore motion distinguish a new echo from a displaced one?

We compared three explanations of apparent echo growth on the approach to Tel Aviv Coast. All use the same four five-minute radar images ending ten minutes before simulated issue. A 9 × 9 pixel patch upstream of the gauge represents the nominal 25-minute path from the last scan to the exact +15 gauge target. Within each of three earlier image transitions, normalized cross-correlation estimates another displacement over a 39 × 39 pixel region centered on the nominal path. A flat template supplies no alternative. We kept the latest source patch fixed and traced it backward under each available movement estimate. A pixel counted as robustly new only when no tested trajectory found earlier rain at that pixel. These are plausible displacements, not calibrated samples from a probability distribution.

On earlier development we fit nonnegative logistic adjustments for (1) the original new-echo fraction, (2) only the robust fraction, or (3) separate coefficients for robust and ambiguous fractions. On later development their Brier errors were 0.01715480, 0.01717016 and 0.01715758. The first arm won. After refitting on the two development splits, its coefficient reproduced the previous direction-constrained adjustment. The frozen winner gave the same probabilities to numerical precision on every panel. Historical radar receipt times are unknown.

| Exact +15 panel | Queries | Winner Brier skill vs growth | Robust-only diagnostic vs growth |
|---|---:|---:|---:|
| Fixed selection | 788 | +0.0045% | +0.0004% |
| Weighted February 2026 | 334 | +0.1627% | +0.0064% |
| Weighted November 2026 | 629 | +0.1527% | +0.0040% |
| Dense winter 2025 | 14,618 | +0.1044% | +0.0021% |
| Dense January 2026 | 3,446 | +0.0817% | +0.0019% |
| Dense February 2026 | 6,374 | +0.0781% | +0.0047% |
| Dense March 2026 | 2,815 | −0.9904% | −0.0174% |

On fixed selection, 312 queries had nominally new echoes. Allowing alternative trajectories reclassified all nominally new pixels in 182 of those queries. Of these 182, 32 verified wet. Both extremes came from the same storm. January 1 at 15:30 was dry with rain two minutes later, while 15:40 was wet. At both targets all nominally new pixels could be explained by other displacements. Filtering those pixels removes a large false increase and a large correct increase. The forced robust-only rule had a fixed 95% relative skill interval from −0.0034% to +0.0028% versus calibrated growth. The weighted and dense February scores use some of the same storms.

Keep calibrated growth. This round added no gain over the previous new-echo rule and did not identify genuine rain onset. Additional tests need independent rainy dates and an estimate of cell growth that can be checked against the next radar scan before relying on exact-minute gauge skill. [Development decision](model-lock.json) · [Calibration, NLL, error cases, rain dates and paired intervals against both frozen radar references](scores.json)
