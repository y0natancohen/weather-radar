# Additional storm test and availability audit

The locked phase 37 candidate was compared with the champion on every eligible +15 target absent from the phase 33–36 splits. Frozen parameters were applied before these scores were inspected. All three storm IDs were disjoint from those split rosters. The earlier phase 32 archive had included the dates in its expanded training and retrospective verification calendar. This comparison tests transfer to additional storms for this challenger. A project-wide blind test still requires new storms.

| Local gauge date | Storm ID | Active wet targets | Champion wet RPS | Selected challenger wet RPS |
|---|---:|---:|---:|---:|
| Dec 29, 2025 | 2520 | 23 | 0.55041 | 0.55704 |
| Mar 29, 2026 | 2548 | 2 | 0.65987 | 0.67988 |
| Mar 30, 2026 | 2549 | 1 | 0.74418 | 0.74543 |

The December storm occurred between training and selection. The March storms occurred after selection ended. Across both buffers, active RPS rose from 0.022119 to 0.022409 on 26 wet targets and 10 dry controls. Wet-only RPS rose from 0.56628 to 0.57374. Each dry control retains the original inverse sampling weight of 64. The two March storms have three wet targets combined. A three-storm confidence interval would have little interpretive value.

The audit subtracted the original split rosters from one continuous reconstruction. This retained all supported target times in the split gaps, including forecasts whose simulated issue-time history reached across a split boundary. No target row was reused, and the wet storm IDs did not overlap. The 689 additional targets occurred on December 29–31, 2025, January 1, March 29–31, and April 1, 2026. Only the three dates listed in the table had supported wet targets outside the prior splits.

The current local archive's first usable four-frame radar origin was February 5, 2024. Four earlier radar quartets were requested from the public IMS GIS archive at times chosen from major gauge episodes. All 16 frames returned HTTP 404. The requested local scan endpoints were January 16, 2022 at 02:30 and 05:40, September 13, 2023 at 07:35, and November 19, 2023 at 14:45. These probes establish availability only for these sequences.

A fresh query to the Tel Aviv Coast gauge returned 80 valid one-minute observations from December 8, 2026 at 10:06 through 11:25 local, directly after the frozen gauge archive ended. Every observation measured zero. Future storms can be evaluated prospectively using a frozen forecast and an issue-time archive of actual inputs. [IMS live gauge query](https://ims.gov.il/en/envista_station_data_time_range/299/Rain_1_min/202612081006/202612081159/1/W/C/M/W) · [IMS radar products and historical requests](https://ims.gov.il/en/node/179) · [Additional scores](buffer_scores.json)
