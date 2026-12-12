# December 6 coastal gauge audit

The original station 299 response contained 1,440 distinct local minute readings. Every value matched the merged archive. There were 209 positive readings, 1,231 explicit zeros and 45.6 mm of measured rain. Thirty-seven zeros fell between two positive minutes. Between 06:00 and 14:59, each hour recorded rain, for a total of 39.4 mm. The gauge cannot establish whether light drops continued between readings at the station, or whether rain continued at another location.

On the five-minute target grid, all 288 times had matched forecasts at all three future leads. A positive exact minute gave 44 wet targets. Bridging a single zero flanked by positive minutes gave 53. Any positive reading within two minutes either side gave 86. The last definition measures nearby rain and is a sensitivity check. Neither alternative was used as an input or substituted for the official truth.

| Lead | Mean probability | Observed wet | Binary Brier | Active RPS | Challenger active RPS |
|---|---:|---:|---:|---:|---:|
| +15 | 7.87% | 15.28% | .11358 | .088510 | .088591 |
| +30 | 7.02% | 15.28% | .12338 | .092393 | .091864 |
| +60 | 6.27% | 15.28% | .14605 | .105756 | .105863 |

Means and Brier scores cover the whole day. Active RPS uses the issue-time active-weather rule and the four equally weighted ordinal thresholds. Each available case counts once because these calendar dates were collected systematically. The +15 baseline gave 21.95% mean rain probability on the 44 wet targets. Setting every forecast to 90% rain while retaining the same conditional intensity mix reduced the wet-only +15 Brier loss from .64916 to .01000 but increased the whole-day Brier loss from .11358 to .68778.

The exploratory adjustment doubles the forecast odds when all three most recent five-minute scans have local median palette rank at least 3 in the station's 3 × 3 pixel neighborhood and at least 0.2 mm was recorded in the 15-minute gauge window ending 20 minutes before issue. Missing inputs disable the boost. This rule uses the historical availability assumption, without receipt-time verification. It affected 14 forecasts per lead. On December 6 it reduced wet-only Brier at all leads but increased dry-only Brier at all leads. On the preceding six days (1,720 matched targets per lead), active RPS improved at +15 and +30 and worsened at +60. Neither interval is a fresh blind test. Keep the serving model.

Run `uv run --locked python research/41-gauge-audit/audit.py` in the research checkout with the local IMS archives and radar caches. Use raw zeros as measured accumulation. Evaluate inferred rain continuity separately and retain explicitly missing data as unknown.
