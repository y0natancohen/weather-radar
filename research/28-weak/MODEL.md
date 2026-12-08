# Can a weak radar echo improve the probability of a single wet minute?

The motivating 04:00 coastal reading was surrounded by ten dry minutes on each side. This experiment asks whether weaker returns covering only part of the projected radar footprint deserve higher probability. It uses the echo fraction and IMS colour rank projected 25 minutes forward from the latest scan, ten minutes old at simulated issue. The preceding two radar scans estimate motion. Archived receipt times are unknown. The colour scale is ordinal. The later gauge observations are used only to score errors and define diagnostic groups.

We tested three nonnegative adjustments to calibrated growth. The first increases with the square root of the projected echo fraction and decreases exponentially with the mean rank inside detected echo. The second also decreases the adjustment as the footprint fills. The third additionally restricts changes to low baseline risks. The second arm won forward development on exact all-query Brier (0.017148 versus 0.017170 for growth). After refitting on both development periods its frozen log-odds coefficient was 0.7571. [Fit and development scores](lock.json)

| Weighted panel | Targets | Brier reduction vs growth | Paired 95% interval |
|---|---:|---:|---:|
| Fixed selection | 788 | +0.048% | −0.275% to +0.185% |
| February | 334 | +0.756% | −5.239% to +0.795% |
| November | 629 | +0.283% | +0.137% to +0.423% |

On fixed selection, Brier was 0.010435 versus 0.010440 for growth and 0.010791 for calibrated live radar. Log loss declined from 0.04465 to 0.04442. Mean predicted probability rose from 1.14% to 1.16%, against a weighted observed rate of 1.47%. The largest weighted gain raised the December 29 08:40 forecast from 12.56% to 14.28% during a shower. The largest weighted loss raised January 12 21:40 from 10.98% to 12.04% after the rain had stopped. The method raised 231 of the 788 probabilities by more than 0.1 percentage point.

For each wet target with a completely dry ten minutes on either side, we matched one similarly isolated dry target on the same local date with the closest baseline log odds, without reusing controls. In development the weak-echo signal exceeded the dry control's value in three of five pairs. In fixed selection this held for neither of two pairs. Weighted November had two of three, and weighted February had no eligible wet targets. These small unweighted diagnostics do not establish a distinguishing signal. [Matched pairs, NLL, wet/dry contributions, calibration, error traces and paired intervals](scores.json)

We also reconstructed the motivating 04:00 wet case using the three radar images whose hashes match the saved 03:45 issue receipts. The projected footprint contained 14.85% echo at a mean conditional rank of 2.23. The new model would have raised 2.13% to **2.43%**. The original issue predates this model and its outcome inspired the study, so the reconstructed probability cannot enter the prospective ledger. [Original issue](../16-forward/shadow/20261208T0145Z.json)

## Dense radar replays

The frozen correction gained 0.025% Brier skill vs growth in winter 2025 (14,618 targets), 0.35% in January 2026 (3,446) and 0.48% in February (6,374). In March it lost 1.90% (2,815 targets, just one wet, 95% interval for skill −4.37% to −0.28%). On each supported scan with nonzero projected echo we recovered or reused the archived rank feature; zero projected echo mathematically gives no adjustment. The other three dense intervals spanned zero. The weighted and dense February panels overlap. Keep calibrated growth as champion.

Pooling the four disjoint dense target lists gave 0.091% lower Brier error on 27,253 forecasts. All seven isolated wet targets with complete neighboring observations occurred in winter 2025. Four had a greater weak-echo feature than a same-date dry control matched on baseline probability. That result does not justify using the feature to identify isolated rain at the gauge.
