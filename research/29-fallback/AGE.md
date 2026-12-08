# How old can the latest usable radar scan be?

The user horizon stays at +15 minutes. A 40-minute-old scan therefore projects rain 55 minutes forward from the scan timestamp. We used the frozen coastal growth calibration and linearly interpolated existing radar projections to the required lead. For long leads the available 40- and 65-minute projections are far apart; the results describe this implementation.

We selected 23,643 identical historical queries with a known Tel Aviv Coast target and projections available at every tested age. There were 181 wet targets on 22 dates. Each row withholds all newer images, creating a controlled delay on a radar-supported cohort. The frozen constant predicts 1.44%. Paired intervals resample two-day blocks within the four calendar periods.

| Latest scan age | Brier skill vs constant | Difference vs fresh radar |
|---|---:|---:|
| 10 minutes | +26.56% | reference |
| 15 minutes | +24.04% | −3.43% |
| 20 minutes | +20.49% | −8.26% |
| 25 minutes | +18.53% | −10.93% |
| 30 minutes | +16.28% | −13.99% |
| 40 minutes | +9.65% | −23.03% |
| 55 minutes | −1.10% | −37.67% |

At 40 minutes the interval vs constant was +3.53% to +16.07%. At 55 minutes it ranged from −13.58% to +7.93%. These scenarios do not establish a universal expiry time. [Paired Brier, NLL, wet/dry error and coverage](age.json)

On 4,928 queries lacking the scheduled complete radar sequence, we selected the most recent complete archived sequence within each age limit. A 15-minute limit recovered 487 (9.9%) and no wet target. A 40-minute limit recovered 2,209 (44.8%) including two wet targets. A 55-minute limit recovered 2,416 (49.0%) and the same two wet targets. Seven other wet targets, all on February 9, 2025, had no suitable earlier sequence within 55 minutes. The two recoverable wet cases illustrate the variability: a 35-minute-old scan gave 8.01% for February 6, 2025 at 14:15 local, and a 25-minute-old scan gave 0.43% for February 3, 2026 at 10:45. Archive coverage only approximates what would have been received in real time.

## Does reducing confidence in old images help?

On two earlier development windows we compared raw radar, a single fitted blend toward the frozen rain frequency, separate age weights, and weights constrained to give older images no more influence than newer ones. The monotone rule won development. After refitting on both development windows it retained 92.0% of radar's departure from climatology at 15 minutes and 86.7% at each tested older age. We froze the weights before scoring the challenger's outputs on the replay cohort. These are reused weather periods.

At 55 minutes the blend reduced Brier error by 2.16% against raw older radar (95% interval +0.41% to +4.34%). Against the constant it gained only 1.08%, with a wide interval (−8.82% to +8.40%). At each of the five shorter ages it lost to unadjusted radar. Do not apply the adjustment operationally. A matched gauge backup is the more relevant reference when available. [Development lock](shrink-lock.json) · [Matched age-specific scores](shrink-scores.json)
