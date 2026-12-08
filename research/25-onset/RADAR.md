# Prospective coastal radar forecast

The 06:15 Jerusalem research issue used the 06:05 radar scan. All four required images arrived before issue. The recorder published at 06:14:43 local. Every probability applies to the gauge minute ending at the target time.

| Lead | Target local | Calibrated growth | Calibrated live radar |
|---|---|---:|---:|
| +5 min | 06:20 | 0.28% | 0.32% |
| +10 min | 06:25 | 0.32% | 0.36% |
| +15 min | 06:30 | 0.35% | 0.36% |
| +30 min | 06:45 | 0.44% | 0.47% |
| +60 min | 07:15 | 0.70% | 0.76% |

[Frozen probabilities, model hashes, retrieval times and per-frame availability](../16-forward/shadow/20261208T0415Z.json)

## Prospective timing correction

The 06:25 issue recorded the first paired timing correction for the exact gauge minute ending at 06:40. The challenger gave 0.3475%, growth gave 0.3475%, and live radar gave 0.3642%. The recording preceded issue by 203.7 seconds. All four input receipts precede issue and match their saved image hashes. The latest radar scan was 06:15. [Paired record](phase-live-20261208T0425Z.json) · [Underlying radar record](../16-forward/shadow/20261208T0425Z.json)

The same inference path reproduced archived 20-, 25- and 35-minute raw projections to within 0.000000018 across two changing historical examples, one per timing direction. It matched the offline correction formula to 1e-12. The faster branch interpolates halfway between calibrated 25- and 35-minute probabilities, as in the frozen experiment. [Historical parity examples](phase-live-parity.json)
