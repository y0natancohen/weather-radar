# Tel Aviv Coast exact-minute timing and offshore echo survival

We replayed the frozen two-way arrival-time correction on 27,253 unique +15 target minutes with complete radar inputs across two winters. The gauge reported rain in 182 targets on 22 local dates. Compared with calibrated growth, the timing correction reduced pooled Brier error by **0.15%** (95% paired two-day interval −0.13% to +0.39%, resampled within winter). Of the 22 dates containing wet targets, 12 favored the correction and 10 favored growth. Dry target minutes accounted for 81% of the net gain. Leaving out any one date preserved the positive pooled estimate, though removing February 3 cut the gain to 0.07%. The four dense periods have distinct target timestamps. Weighted seasonal samples overlap some of those periods and are reported separately. [Date-level scores, paired intervals and influence](timing-audit.json)

## Upward versus downward timing adjustments

An earlier observed radar motion error can move the estimated arrival either way. We tested allowing only probability increases, only decreases, both using one coefficient, or separately fitted coefficients. Training used the two historical development splits and selected on exact-minute Brier error. Upward-only tied with separately fitted coefficients on development and won by prelisted order. Its frozen weight was 56.7%. Inputs are the four historical radar images available under a simulated ten-minute scan age. Archived receipt times are unknown.

| Historical panel | Queries | Brier skill vs growth | Brier skill vs earlier timing correction |
|---|---:|---:|---:|
| Fixed selection | 788 | +0.22% | +0.13% |
| February weighted | 334 | +2.91% | +2.07% |
| November weighted | 629 | +0.36% | +0.28% |
| Winter 2025 dense | 14,618 | +0.32% | +0.29% |
| January 2026 dense | 3,446 | −0.002% | −0.03% |
| February 2026 dense | 6,374 | +2.40% | +1.70% |
| March 2026 dense | 2,815 | −2.76% | −5.20% |

The fixed-selection 95% interval was −0.54% to +0.63% vs growth. The largest gain raised the December 28 11:00 forecast from 11.2% to 20.6% during a sustained shower. The largest loss raised January 9 07:30 from 5.7% to 29.3%, despite dry readings for the target and all ten surrounding minutes. The 12 selection onsets received exactly the same aggregate score as growth. March had only one wet target. Keep growth as champion. This triggered a further experiment asking whether gauge history ending 35 minutes before issue under a simulated reporting delay can separate these two situations. [Frozen rule](asymmetry-lock.json) · [Scores, cases, calibration, NLL and block intervals](asymmetry-scores.json)

We tested requiring at least one measured wet minute in a 30-, 60- or 180-minute gauge history ending 35 minutes before issue. Development selected the radar-only rule. All seven replay panels therefore reproduced the upward-only probabilities exactly. This test adds evidence about feature selection, but contributes no independent forecast gain. [Gauge-history development comparison](wet-rises-lock.json)

Tracking whether an upstream echo persisted or disappeared lost 2.84% on fixed selection. Of 178 substantially lowered forecasts, 75 verified wet. A follow-up that constrained the directions of the probability changes essentially tied growth on selection. [Offshore methods and error analysis](MODEL.md)

The 06:20 Tel Aviv Coast target verified dry. At 06:44 the gauge still lacked an exact observation for the 06:40 target. The 06:45 issue recorded a separate new 07:00 comparison before its deadline. [Current and previous issued forecasts and verified outcomes](FIELD.md)

## How much did using radar contribute?

The frozen no-weather reference always gives 1.44%, estimated during the original training period. On the same 27,253 radar-supported +15 targets, growth reduced Brier error **26.57%** against that reference (95% interval +17.68% to +35.32%). Two-way radar timing reduced it 26.68%. The observed wet frequency was 0.67% in these two replay winters. This comparison measures the value of the whole radar forecast, whereas the 0.15% comparison above isolates the timing correction. The gauge is at Tel Aviv Coast, and no household rain observations enter this calculation. [Matched reference and intervals](reference-skill.json)
