# Growth correction with moderate spatial smoothing

The frozen candidate passed selection against the live benchmark on 580 paired starts. At 15 minutes it gained 0.0230 weighted CSI and 0.0284 central CSI. In central Tel Aviv it detected 225 additional wet pixels and produced 84 fewer false-positive pixels. The two shorter horizons reproduced the incumbent exactly on every evaluated day. At the individual home pixel, 30-minute CSI fell from 0.455 to 0.435 despite the regional gain.

| Scan-time lead | Incumbent weighted CSI | Challenger weighted CSI |
|---|---:|---:|
| 5 min | 0.6920 | 0.6920 |
| 10 min | 0.6158 | 0.6158 |
| 15 min | 0.5397 | 0.5626 |
| 30 min | 0.3913 | 0.4099 |
| 60 min | 0.2049 | 0.2273 |

The frozen long-lead forecasts smooth over four radar pixels and add half the projected recent error, with a 15-minute decay half-life. The decision threshold is 0.35 at 15 minutes and 0.30 at 30 and 60 minutes. The source requires a manifest listing the full scheduled archive, a supported subset, and SHA-256 hashes of its frames. The score uses all calendar days in the manifest for the paired two-day uncertainty check, including days with no supported cases.

[Registered comparison](REGISTRATION.md) · [Development trials](development.json) · [Locked candidate](freeze.json) · [Selection scores](selection.json)
