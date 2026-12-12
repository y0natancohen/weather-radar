# Live field verification on December 8

The 06:45 Jerusalem issue recorded all five radar horizons and the separate gauge and timing forecasts before the deadline. The 06:35 latest radar scan was ten minutes old at issue. Both regional stations supplied all six required ten-minute reports ending at 05:50, with Bet Dagan wind. The coastal gauge supplied the complete hour ending at 06:10 plus the prior 4,320 minutes. Ashdod’s rain raised the regional estimate again.

| Target minute ending locally | Radar growth | Calibrated live radar |
|---|---:|---:|
| 06:50 | 0.28% | 0.32% |
| 06:55 | 0.32% | 0.36% |
| 07:00 | 0.35% | 0.36% |
| 07:15 | 0.44% | 0.47% |
| 07:45 | 0.70% | 0.76% |

At +15 the phase correction also gave 0.35%. Local and regional gauge backups gave 1.09% and 3.57%, respectively. [Radar issue](../16-forward/shadow/20261208T0445Z.json) · [Frozen timing forecast](../25-onset/phase-live-20261208T0445Z.json) · [Regional issue](../24-stations/work/joint-live/20261208T0445Z/issue.json)

At 06:44 the field ledger had 60 verified radar forecasts on 37 distinct target minutes, three wet. The station verified 06:20 as dry, including the +15 local and regional backups both at 1.09% and the original backup at 0.75%. A broader exact-minute query also verified the earlier experimental Ashdod warning for 06:05 as dry. Its 4.67% forecast had Brier error 0.00218, compared with 0.000056 for its 0.75% coastal reference. That earlier Ashdod rule used a different model from today's joint regional forecast. The 06:00 six-hour memory candidate also verified dry, with 0.92% versus its reference at 0.75%.

At 06:44:35 the official source provided observations through 06:25. The 06:30 and 06:40 ground outcomes were still missing. Rain at 06:40 cannot yet be inferred from 06:25. [Gauge response and receipt](../16-forward/cache/verification/20261208T044435767737Z-a84cb5dccecc65e5c216775a39643a239cd4dc3c3d3223c6fdeacff39e657009.json.gz) · [Regional outcomes](../24-stations/joint-live.json) · [Ashdod forecast saved before issue](../24-stations/work/second-site/20261208T0350Z-55m.json)

The first upward-only challenger for the 06:50 issue was saved at 06:48:52 for the exact 07:05 minute. The 06:40 radar image returned HTTP 404 three times and arrived on the fourth attempt at 06:48:51. Upward-only, symmetric timing, and growth all gave 0.34748%, so this case tests successful inference and receipt handling but cannot distinguish the timing models. Calibrated live radar gave 0.36419%. The read-only verifier scores any future official observation for all four forecasts together. [Immutable forecast](asym-live-20261208T0450Z.json) · [Verification](asym-live-verification.json) · [Radar retrieval attempts](../16-forward/shadow/20261208T0450Z.json)
