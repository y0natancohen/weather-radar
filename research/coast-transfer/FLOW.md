# Where the signals go

The two products follow different paths. [The phone renderer](../../serving/app.js) reads `grid` only, including the percentage above each five-class bar. [The API](../../serving/public/worker.ts) exposes the Coast specialist separately. Guest Home maps to full-image pixel (464, 459), about 3.2 km from the gauge. The Coast training and serving coordinates agree at (461, 463). Compare the same issue, location and target before attributing a difference to the model.

## Radar and gauge paths

- [The grid](../../serving/grid.py) uses four scans ending ten minutes before issue. Steps 2, 5, 8 and 14 project the last frame by 10, 25, 40 and 70 minutes. [Phase 57](../57-now/README.md) fits Now from square-root coverage, smoothed rank and persistence. [Regional Phase 59](../59-local/README.md) adds local mean echo ranks from the two newest unprojected frames. The deployed future grid maps coverage to probabilities. [Phase 58](../58-future/replay.py) already tests the Now triplet alongside the projected triplet. Selection kept both at +15 and +60 and projected coverage alone at +30. Neither radar candidate uses station inputs.
- [The Coast reference](../49-coast-combinations/extra_reference.py) uses projected coverage, live echo and a local maximum plus minute-gauge history through issue −20. Missing gauge minutes invalidate the hour. Radar evidence, rain in the hour or missing gauge history opens the correction gate. Otherwise the forecast stays at the reference. The [station blend](../49-coast-combinations/coast_packet.py) uses recent radar context and station features. It lacks Phase 57's transported rank and persistence pair.
- [Phase 51](../51-coast-aux-replay/challenger.py) adds a weather correction to the active Phase 49 log odds. [Input selection](../50-live-inputs/auxiliary.py) restricts revisions to receipt by issue. LLBG observations are 20–120 minutes old, infrared uses the last half-hour boundary at least 30 minutes old plus its predecessor, and soundings are 210–1,320 minutes old. GFS uses previous-day forecasts for the target hour rounded down in UTC, onshore and offshore. The live and [benchmark](../coast-benchmark/sensor_archive.py) scales agree for the wind fields, including their different units (airport knots / 20, sounding m/s / 20, GFS km/h / 40).

## Issued forecasts through 2026-12-16 19:45 UTC

All 3,336 forecasts from 1,112 archived Phase 51 packets reproduced within 1e−12. The correction ran on 788, 792 and 795 issues at +15, +30 and +60 respectively. I masked one group at a time, clearing its values and presence flags and keeping the gate and fit fixed. A change means an absolute probability difference above 1e−12. This measures reliance, not forecast skill.

| Group | Issues with any value at +15 | Changed forecasts across three leads |
|---|---:|---:|
| Airport | 1,112 | 2,375 |
| Infrared | 933 | 0 |
| GFS | 1,112 | 2,375 |
| Sounding | 1,042 | 0 |

[The frozen fit](../51-coast-aux-replay/fit.json) assigns zero weight to both the values and presence flags of infrared, soundings and both low-cloud fields at all leads. No packet contained either low-cloud field. More frequent polling alone cannot activate these fields.

The airport rain indicator was present on 109 issues, all positive. [Live ingestion](../../serving/optional_sources.py) treats an absent weather string as unknown. On 283 issues the corresponding raw report contained CAVOK with no rain code. The benchmark checks for CAVOK in the observation before trend or remark tokens and encodes that as dry. Recheck those tokens before applying the same rule live. A measured zero and missing data have distinct coefficients. Blindly filling all missing codes with zero would change the fitted model's behavior.

## Station delay intervention

[The station panel](../49-coast-combinations/live_client.py) ends 30 minutes before issue. [The rain history](../47-gauge-fusion/features47.py) accepts a latest sample only within one reporting interval. Kfar's five-minute cadence on a five-minute grid requires an exact sample at issue −30. Of 1,112 issues, 1,020 had an older latest reading and 50 had none. The Kfar subset was empty on 1,070 issues, including 778 of 788 active +15 issues. Only four issues had positive Kfar peer history. Separately, 112 issues lacked non-Coast surface features. [Phase 49](../../serving/coast_blend.py) can run with named but empty subsets, so a successful response does not establish station coverage.

I replayed the same 1,683 registered `v2-centered` evaluation pairs using complete centered five-minute labels. The baseline matched every incumbent probability exactly. I removed all Kfar rows newer than issue −55, then independently removed Kfar entirely. The two interventions produced identical probabilities on every row and changed 1,479 relative to the baseline. As a diagnostic, I also placed only the older rain history into the expected slots, shifting its clock 25 minutes forward on an in-memory copy. This last variant leaves Kfar surface data out and does not teach the model the true sample age.

| Input treatment | +15 Brier | +30 | +60 | Equal-lead mean |
|---|---:|---:|---:|---:|
| Registered inputs | 0.094463 | 0.118488 | 0.153021 | 0.121991 |
| Kfar delayed to −55 or removed | 0.094382 | 0.118402 | 0.153851 | 0.122212 |
| Older rain in fixed slots | 0.094583 | 0.118440 | 0.153193 | 0.122072 |

The delay hurts the average on this benchmark, with the loss concentrated at +60. It slightly improves +15. The Kfar gap cannot account for the radar-only transfer result. A follow-up must preserve observation timestamps, train with receipt-time missingness and actual age, and compare against no donor on the same eligible issues.

## Reproduction

Run from the weather-radar directory. The ledger command runs read-only on the ledger host. It prints only counts. The private snapshot uses [the Phase 51 export schema](../51-coast-aux-replay/export_live.py) with the archived `phase51` object retained on each production record. The standard reduced export omits this metadata. The snapshot audit does not use labels.

```sh
python3 research/coast-transfer/flow.py --ledger "$LEDGER" --cutoff 1797450300
uv run --locked python research/coast-transfer/flow.py --snapshot "$PRIVATE_SNAPSHOT"
uv run --locked python research/coast-transfer/flow.py --benchmark "$BENCHMARK_V2_CENTERED"
```
