# Exact-minute transfer on the Tel Aviv Coast, October 7–November 3, 2024

The 28-day calendar contained 8,068 scheduled targets. We excluded 27 because the clock change gave different scans the same filename. All 8,041 remaining targets had gauge labels. None was wet. The underlying one-minute records and the 4,038 reconciled ten-minute intervals also recorded zero rain. This evaluates predicted rain on recorded dry minutes at the coastal station. A gauge failure common to both products cannot be ruled out by this comparison.

All 28 days were disjoint from earlier scoring tables and registered periods in the updated inventory. The replacement registration was made before retrieving its labels. Two of four weekly noon radar probes returned HTTP 200, the other two returned 404. April 2025 was rejected after discovering the same 28 days in phase 12's prose registration. We retained the original registration and acquired labels in rejected-april-2025. April 2026 also overlapped older scoring tables.

Daily deterministic dry sampling produced 280 cases. 71 had four valid frames and 209 could not be scored. The final status counts across 1074 distinct frames were {'ok': 628, '404': 444, 'unsupported': 2}. Matched date coverage was 20/28. Dates with no matched cases: 2024-10-10, 2024-10-11, 2024-10-12, 2024-10-13, 2024-10-14, 2024-10-16, 2024-10-20, 2024-10-25. Coverage is conditional on archive availability. Dry cases retain their original inverse inclusion weights; no values were imputed for missing forecasts.

| Frozen model | Brier error | Log loss | Mean rain probability |
|---|---:|---:|---:|
| Calibrated growth | 0.00001211 | 0.003486 | 0.348% |
| Calibrated live advection | 0.00001326 | 0.003649 | 0.364% |
| Weather-block correction | 0.00001212 | 0.003488 | 0.348% |

Relative Brier reductions use the same matched cases. Parentheses give paired 95% intervals from 5,000 resamples of the fourteen fixed two-day blocks.

- Growth against live: +8.70% (+8.23% to +8.97%).
- Weather-block against growth: -0.11% (-0.65% to +0.16%).
- Weather-block against live: +8.59% (+7.92% to +8.97%).

The highest sampled growth forecast for a recorded dry target was 0.38% on October 23 at 14:45 local. Live advection gave 0.36% for that minute. The gauge stayed dry before and after it. No missed wet minutes or rain onsets could be assessed. Forecast replay assumes a ten-minute radar age and a twenty-minute gauge delay; historical delivery times are unknown.

Keep the existing champion. An independent calendar with rain is still required to judge wet-target performance.
