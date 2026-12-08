# Could one older scan recover a coastal +15 forecast?

The 07:45 issue lacked the newest of its four required images. We used the existing five-minute radar replay clocks for January–March 2025 and January–March 2026 to test how often an uninterrupted four-image sequence ending five minutes earlier was available. Missing issues refer to archived image support. Historical receipt times were unknown. After checking the exact target gauge minute and period end, the same usable target clock included 32,187 requests.

| Replay | Incomplete scheduled sequence | Prior complete sequence and projection | Wet targets among missing | Wet among recovered |
|---|---:|---:|---:|---:|
| Winter 2025 | 1,486 | 290 | 8 | 0 |
| January 2026 | 279 | 51 | 0 | 0 |
| February 2026 | 1,679 | 106 | 1 | 0 |
| March 2026 | 1,484 | 40 | 0 | 0 |
| **Total** | **4,928** | **487 (9.88%)** | **9** | **0** |

The prior final scan was 15 minutes old at issue. We interpolated its archived 25- and 35-minute growth projections to 30 minutes from scan time and applied the fixed +15 coastal growth calibration. This estimates probability at the original exact timestamp with the existing calibration; no additional coefficients were fitted. On the 487 recoverable dry targets it predicted 0.35% on average, compared with the training constant of 1.44%. Brier error was 0.0000125 vs 0.0002081. This comparison contains zero rainy cases, so it cannot establish detection skill during outages.

As a separate stress test we withheld the current radar sequence on 26,764 requests where both consecutive sequences had projections. There were 182 wet targets on 22 dates. The older projection had Brier 0.005165 and decreased error **24.18%** against the constant (paired two-day interval +16.17% to +33.14%). With fresh radar the Brier was 0.005001, so the older estimate had **3.29% more error** (1.02% to 5.95%). This quantifies simulated delay on radar-supported weather. It cannot replace verification under actual missing-frame conditions. Retain fresh radar and record the older projection prospectively when a complete earlier sequence was received before issue. [Exact overlap, matched scores and recoverable target minutes](stale-radar.json)
