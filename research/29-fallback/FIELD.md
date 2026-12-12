# Coastal forecasts and verification, December 8 morning

The Tel Aviv Coast gauge recorded **0 mm at 07:30 Jerusalem**. At the 07:15 issue, calibrated growth, the two-way timing correction and the upward-only rule each gave 0.35%. The two improved coastal and regional backups both gave 1.09%. At 08:14:23 the official station query included measurements through **07:55**. The missing 08:00 and 08:04 outcomes remain pending in that receipt. Across earlier issues, 83 verified radar versions cover 51 distinct target minutes, three wet on one date. At +15 there are 18 verified targets and one wet observation. [Official 07:30 verification](../16-forward/shadow-verification/20261208T0515Z.json) · [Latest checked station packet](../16-forward/cache/verification/20261208T061423493306Z-428045b1dd9dadf2cd30449cb72f673adc2f6b4077a02650afc1a07260ad72c5.json.gz)

The 08:15 issue missed the 08:05 radar frame. Three requests returned HTTP 404 and the fourth returned a connection timeout. The other three required frames were received by 08:13:47. A complete gauge backup with its coastal window ending 07:40 and both station series through 07:20 was recorded at 08:13:47. For **08:30**, the improved local and regional backups gave **1.09%** and the original one-hour backup gave **0.75%**. No fresh radar probability was issued at this deadline. [Radar attempt and receipts](../16-forward/shadow/20261208T0615Z.json) · [All gauge forecasts and inputs](../24-stations/work/joint-live/20261208T0615Z/issue.json)

The same 08:05 radar scan reached the off-grid recorder before its **08:17** issue, using a 12-minute scan age. For the minute ending at 08:32, calibrated interpolation, the nearest-time forecast, reversed interpolation and the four-offset mean all gave **0.35%**. This is a real before-and-after example of scan availability changing across nearby issue deadlines. [Off-grid forecasts and receipt times](../28-weak/offgrid-live-20261208T0617Z.json)

A second official check at **08:18:07** still returned no measurement for 08:00 or 08:04; the last known gauge minute was 07:55. [Second exact-minute source packet](../16-forward/cache/verification/20261208T061807642249Z-30e72201529cfe58ac2fd1238ca736724971c3d1d44e06fb5212251fdebe5d44.json.gz)

The next regular radar issue at **08:20** recorded all five leads at 06:18:50 UTC after recovering the required 08:10 frame. The timing challengers both matched calibrated growth at +15. Each percentage refers to the single gauge minute ending at the target. [Radar issue](../16-forward/shadow/20261208T0620Z.json) · [Timing correction](../26-survival/asym-live-20261208T0620Z.json)

| Horizon | Local target | Growth | Calibrated live radar |
|---|---|---:|---:|
| +5 min | 08:25 | 0.28% | 0.32% |
| +10 min | 08:30 | 0.32% | 0.36% |
| +15 min | 08:35 | 0.35% | 0.36% |
| +30 min | 08:50 | 0.44% | 0.47% |
| +60 min | 09:20 | 0.70% | 0.76% |

At 08:17:07 a separate revision used the recovered 08:05 scan to forecast the **original 08:30 target**. Radar gave 0.35%, replacing the early gauge-only research estimate of 1.09% for that timestamp in the revision comparison. Both records are preserved. The later forecast had 12.87 minutes of lead. It belongs in a revision evaluation, separately from the original +15 score. [Revision and provenance](update-20261208T0615Z.json) · [Verification](updates-verified.json)

The 08:24:41 official query for the 08:00 and 08:04 targets still contained observations only through 07:55. Those two outcomes remain pending in that receipt.
