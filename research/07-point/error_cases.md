# Where exact-minute probabilities changed

This audit compares the frozen finalist and calibrated radar reference on matched +15-minute forecasts from a simulated request 10 minutes after the latest scan. The target is the one-minute gauge increment ending at the printed time. Neighboring minutes supply context only. Comparisons use unrounded probabilities. Counts below refer to actual sampled records. Means and Brier changes restore inverse-sampling weights.

## February 2026

| Gauge outcome | Sampled minutes | Dates | Better / worse / tied | Mean reference / finalist probability | Contribution to Brier gain |
|---|---:|---:|---:|---:|---:|
| Dry | 308 | 28 | 266 / 42 / 0 | 0.5% / 0.4% | -0.000027 |
| Wet | 26 | 3 | 20 / 6 / 0 | 24.2% / 28.6% | +0.000210 |

A positive contribution means lower Brier error for the finalist. The two contributions sum to the panel's overall improvement.

- Wet minutes assigned a lower probability: 6 on 3 dates. 4 had a wet gauge minute within two minutes either side, 1 had a radar echo at the gauge in the last input, and 1 had a raw growth-model score below 0.10. 1 had at least one wet gauge reading in the 30-minute history ending 30 minutes before the scan.
- Dry minutes assigned a higher probability: 42 on 4 dates. 13 had a wet gauge minute within two minutes either side, 19 had a radar echo at the gauge in the last input, and 11 had a raw growth-model score below 0.10. 12 had at least one wet gauge reading in the 30-minute history ending 30 minutes before the scan.

| Finalist risk band | Sampled minutes | Wet minutes | Distinct dates / rainy dates |
|---|---:|---:|---:|
| <5% | 285 | 3 | 28 / 2 |
| 5–20% | 23 | 8 | 3 / 3 |
| 20–50% | 18 | 9 | 3 / 3 |
| ≥50% | 8 | 6 | 3 / 3 |

Largest weighted changes within each observed outcome and direction. Dates and times are local. Gauge sequences run from target−2 through target+2 minutes, with the target in the middle. Radar sequences cover the four input times (scan−15, −10, −5, scan) at the gauge pixel. A 1 indicates rain or an echo, a 0 indicates dry, and ? indicates missing. The raw growth score is an uncalibrated radar value.

| Outcome and change | Target | Reference → finalist | Gauge sequence | Radar sequence | Raw growth | Sampling weight |
|---|---|---:|---|---|---:|---:|
| Wet, worse | 23 Feb 18:55 | 22.6% → 15.3% | 00100 | 0000 | 0.669 | 1 |
| Wet, better | 03 Feb 06:00 | 36.5% → 51.7% | 01101 | 1101 | 0.970 | 1 |
| Dry, worse | 03 Feb 05:40 | 41.9% → 56.1% | 01011 | 0001 | 1.000 | 1 |
| Dry, better | 23 Feb 19:00 | 32.2% → 19.8% | 10001 | 0001 | 0.721 | 1 |

## 23 November–6 December 2026

| Gauge outcome | Sampled minutes | Dates | Better / worse / tied | Mean reference / finalist probability | Contribution to Brier gain |
|---|---:|---:|---:|---:|---:|
| Dry | 479 | 14 | 225 / 254 / 0 | 1.5% / 1.6% | -0.000319 |
| Wet | 150 | 5 | 102 / 48 / 0 | 20.8% / 23.2% | +0.001136 |

A positive contribution means lower Brier error for the finalist. The two contributions sum to the panel's overall improvement.

- Wet minutes assigned a lower probability: 48 on 5 dates. 41 had a wet gauge minute within two minutes either side, 9 had a radar echo at the gauge in the last input, and 3 had a raw growth-model score below 0.10. 29 had at least one wet gauge reading in the 30-minute history ending 30 minutes before the scan.
- Dry minutes assigned a higher probability: 254 on 5 dates. 85 had a wet gauge minute within two minutes either side, 98 had a radar echo at the gauge in the last input, and 82 had a raw growth-model score below 0.10. 153 had at least one wet gauge reading in the 30-minute history ending 30 minutes before the scan.

| Finalist risk band | Sampled minutes | Wet minutes | Distinct dates / rainy dates |
|---|---:|---:|---:|
| <5% | 423 | 49 | 14 / 5 |
| 5–20% | 73 | 26 | 5 / 5 |
| 20–50% | 97 | 51 | 5 / 5 |
| ≥50% | 36 | 24 | 3 / 3 |

Largest weighted changes within each observed outcome and direction. Dates and times are local. Gauge sequences run from target−2 through target+2 minutes, with the target in the middle. Radar sequences cover the four input times (scan−15, −10, −5, scan) at the gauge pixel. A 1 indicates rain or an echo, a 0 indicates dry, and ? indicates missing. The raw growth score is an uncalibrated radar value.

| Outcome and change | Target | Reference → finalist | Gauge sequence | Radar sequence | Raw growth | Sampling weight |
|---|---|---:|---|---|---:|---:|
| Wet, worse | 03 Dec 14:20 | 26.5% → 11.1% | 01111 | 0000 | 0.606 | 1 |
| Wet, better | 06 Dec 13:00 | 23.8% → 46.7% | 00100 | 1100 | 0.936 | 1 |
| Dry, worse | 04 Dec 10:00 | 41.9% → 56.0% | 10010 | 0000 | 0.999 | 1 |
| Dry, better | 04 Dec 21:30 | 27.0% → 24.2% | 01010 | 0101 | 0.765 | 30 |

