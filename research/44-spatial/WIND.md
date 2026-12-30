# Can surface wind carry a gauge label to another location?

This is a reconstruction of observed weather, scored separately from a forecast. Each gauge in turn acts as a target with its own verified peak label. Exclude that gauge from the donor pool at all times. The held-out station's rain never enters its own proxy. The coastal station's observed ten-minute wind is available as a regional covariate, including when testing the coastal gauge; wind and rainfall are separate channels.

Use the last completed ten-minute WS/WD observation ending at or before target time from IMS station 178, Tel Aviv Coast. WS is mean surface speed in m/s. WD is the meteorological bearing the wind comes from. Reverse that bearing to get the travel vector. Use the nearest potential donor for which the donor-to-target direction falls within 30° of the travel vector, the cross-track distance is at most 3 km, wind is at least 1 m/s, and the along-track travel time rounds to 1–90 minutes. Use a single observed wind for that trajectory. A surface parcel moving in a straight line is an approximation to rain-cell motion.

Assign the selected donor's peak class centered on target time minus estimated travel time. Both donor and verifying target use the maximum one-minute accumulation over offsets −4 through +5. Gaps leave the result unknown. For the paired comparisons, the wind-shifted donor, same donor at target time, and nearest gauge at target time must all be valid. Report geometry-only support, end-to-end coverage, and matched wet counts. The offline target-time wind may arrive later; this experiment does not test a live forecast. No thresholds are selected from either calendar.

A deterministic five-class proxy scores normalized RPS equal to absolute class error divided by four. Lower is better. Wet CSI is wet hits divided by wet hits plus misses plus false alarms. A network event starts after more than six hours between recorded wet minutes across the network; data gaps can split events. Include a one-hour shoulder on either side. For uncertainty, resample whole events, retaining all gauges' simultaneous observations and all paired methods together. Counts of events and labels matter because consecutive windows overlap.

Run `uv run --locked python research/44-spatial/wind_proxy.py` to print both the directly recorded and reconciled-gauge comparisons, coverage by target, per-event differences, and the grid support diagnostics.

The two calendars are February 1–28 and November 23–December 6, 2026, in Israel local time. Use the IMS ten-minute surface archive already collected by the project ([IMS observation channels](https://ims.gov.il/en/ObservationDataAPI)). The optional reconciliation pass adds zeros only when nonnegative one-minute increments exhaust an independent same-station ten-minute total; an explicit invalid reading or conflicting total leaves the window unknown. This uses data available only after the aggregate closes and applies exclusively to offline labels. Separate the matched comparison from the broader same-time nearest-gauge coverage in the machine-readable output.

## Results

Six stations participated. Their pairwise distances ranged from 7.66 km (Tel Aviv Coast–Bet Dagan) to 61.96 km (Ashdod Port–Ariel). The surface wind channel covered every scheduled target. The strict, six-station comparison that required complete raw minutes for both donors and all three methods retained **one February case and five later cases**, all wet. Sparse event-only channels at the geographically nearest gauge prevented many same-time comparisons. These retention conditions can distort wet/dry frequency.

The sensitivity allowing independently reconciled donor zeros had substantially more support. The first three rows below use exclusively direct, fully observed target truth at Coast, Nahshon and Ariel. The final three rows include target sites with reconciled zeros. All methods use exactly the same cases within each block.

| Target truth | Proxy | February cases / wet | Feb RPS ↓ | Nov–Dec cases / wet | Nov–Dec RPS ↓ | Nov–Dec wet CSI ↑ |
|---|---|---:|---:|---:|---:|---:|
| Three direct stations | Nearest simultaneous | 2,984 / 45 | 0.00360 | 2,053 / 301 | 0.06917 | 0.429 |
| Three direct stations | Upwind donor simultaneous | 2,984 / 45 | 0.00327 | 2,053 / 301 | 0.07440 | 0.411 |
| Three direct stations | Wind-shifted donor | 2,984 / 45 | 0.00578 | 2,053 / 301 | 0.08159 | 0.299 |
| Six stations | Nearest simultaneous | 4,868 / 64 | 0.00344 | 3,175 / 435 | 0.06110 | 0.417 |
| Six stations | Upwind donor simultaneous | 4,868 / 64 | 0.00334 | 3,175 / 435 | 0.06591 | 0.387 |
| Six stations | Wind-shifted donor | 4,868 / 64 | 0.00534 | 3,175 / 435 | 0.07425 | 0.275 |

Across six stations from November 23 through December 6, transport detected **195 of 435** wet cases, missed 240, and produced 275 false alarms. The nearest simultaneous comparison detected 257, missed 178, and produced 181 false alarms. Median wind travel time was 55 minutes. The storm-only transport-minus-nearest RPS differences were −0.07273, −0.00704, 0 and +0.03652 per network storm. Pooling storm cases yielded +0.02968 (four-storm paired bootstrap 95% interval −0.06349 to +0.03629). Agreement varied by storm and the later interval spans zero. Across all six gauges the comparison covered 3,175 of 24,180 later station-targets (13.1%). Ashdod had no eligible upstream geometry in either calendar. The evidence favors the same-time nearest comparator over this wind rule in both calendar averages. It does not warrant replacing primary ground truth with proxy labels.

## Near-home grid coverage

The following percentages use the November–December calendar. Grid coordinates are offsets from central Tel Aviv, 32.08° N, 34.78° E. Each cell had 4,030 potential verification times. Each entry is the percentage for which a wind-aligned donor produced a label, with direct / reconciled donor windows. The grid has no independent target gauge at these cells. Coverage therefore measures how often the method returns an estimate; it cannot establish agreement or accuracy.

| Offset north | 2 km west | Center longitude | 2 km east |
|---|---:|---:|---:|
| +2 km | 13.2% / 17.3% | 7.0% / 15.7% | 11.6% / 17.6% |
| +0 km | 13.2% / 24.2% | 11.3% / 24.8% | 16.3% / 26.3% |
| -2 km | 13.3% / 47.9% | 22.4% / 50.5% | 22.9% / 38.8% |

Across 36,270 cell-times the direct method returned 5,288 labels (14.6%) and the reconciled sensitivity returned 10,599 (29.2%). The nearest gauge was 0.45–5.98 km away depending on the cell. No withheld pair in this network samples the sub-5 km distances relevant to much of this grid. At the center, 457 direct labels were supported (446 Coast, 11 Bet Dagan). After reconciliation, 1,000 were supported (446 Coast, 554 Bet Dagan). Keep other cells and times unknown. A true nearby matched pair and radar-derived storm motion would test the two main limitations of this reconstruction.
