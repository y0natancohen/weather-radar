# Month-by-month +15-minute transfer

At the Tel Aviv Coast gauge, 2,957 matched forecast targets spanning 88 wet dates yield weighted ranked probability error 0.004312. The previous-date gauge frequency baseline scores 0.005042. The relative reduction is +14.47% (paired 95% interval +11.96% to +16.85%).

Each month's model uses radar and gauge windows completed strictly before the month began. All models exclude February 2026 and November 23–December 6, 2026 from training. Past months outside those dates can later become training data. New storms on adjacent dates can share weather systems. Scores use measured five-class labels, a ten-minute radar age and the five-minute issue grid. Replay does not establish historical receipt times.

Each verification month keeps every wet grid target and dry grid targets satisfying the same fixed hash rule as the acquisition schedule (4/256). Wet targets receive weight 1 and dry targets weight 64. Both models score identical verified sequences. Arbitrary additional cached dry minutes are excluded. Missing imagery can vary with weather, so weights correct the sampling design only. Intervals resample two-day blocks within each scored calendar month. Dry-only months are identified by zero wet dates.

| Month | Requested | Matched | Wet dates | Radar RPS | Earlier frequencies RPS | Skill |
|---|---:|---:|---:|---:|---:|---:|
| 2023-12 | 200 | 0 | — | — | — | no supported sampled targets |
| 2024-01 | 349 | 0 | — | — | — | no supported sampled targets |
| 2024-02 | 306 | 1 | — | — | — | earlier radar lacks at least one class |
| 2024-03 | 168 | 0 | — | — | — | no supported sampled targets |
| 2024-04 | 142 | 0 | — | — | — | no supported sampled targets |
| 2024-05 | 135 | 0 | — | — | — | no supported sampled targets |
| 2024-06 | 132 | 0 | — | — | — | no supported sampled targets |
| 2024-07 | 130 | 0 | — | — | — | no supported sampled targets |
| 2024-08 | 150 | 38 | — | — | — | earlier radar lacks at least one class |
| 2024-09 | 138 | 40 | — | — | — | earlier radar lacks at least one class |
| 2024-10 | 126 | 63 | — | — | — | earlier radar lacks at least one class |
| 2024-11 | 155 | 105 | — | — | — | earlier radar lacks at least one class |
| 2024-12 | 227 | 223 | 8 | 0.008584 | 0.009328 | +7.98% |
| 2025-01 | 153 | 140 | 4 | 0.003024 | 0.003313 | +8.71% |
| 2025-02 | 251 | 236 | 11 | 0.006222 | 0.008275 | +24.81% |
| 2025-03 | 186 | 173 | 6 | 0.001479 | 0.001849 | +19.98% |
| 2025-04 | 127 | 102 | 2 | 0.000775 | 0.000682 | -13.64% |
| 2025-05 | 137 | 124 | 1 | 0.000095 | 0.000124 | +23.48% |
| 2025-06 | 128 | 9 | 0 | 0.000000 | 0.000028 | +99.95% |
| 2025-07 | 136 | 0 | — | — | — | no supported sampled targets |
| 2025-08 | 151 | 75 | 0 | 0.000000 | 0.000023 | +99.95% |
| 2025-09 | 137 | 124 | 0 | 0.000000 | 0.000021 | +99.84% |
| 2025-10 | 166 | 124 | 1 | 0.000610 | 0.000747 | +18.30% |
| 2025-11 | 152 | 118 | 3 | 0.003064 | 0.003784 | +19.02% |
| 2025-12 | 341 | 339 | 12 | 0.013437 | 0.016175 | +16.92% |
| 2026-01 | 201 | 182 | 10 | 0.008757 | 0.009402 | +6.86% |
| 2026-02 | 154 | 132 | 3 | 0.001943 | 0.002457 | +20.92% |
| 2026-03 | 235 | 200 | 12 | 0.007991 | 0.009845 | +18.83% |
| 2026-04 | 144 | 90 | 4 | 0.001491 | 0.001275 | -16.96% |
| 2026-05 | 131 | 34 | 1 | 0.000917 | 0.000894 | -2.47% |
| 2026-06 | 149 | 5 | 0 | 0.000000 | 0.000021 | +99.98% |
| 2026-07 | 147 | 0 | — | — | — | no supported sampled targets |
| 2026-08 | 133 | 3 | 0 | 0.000000 | 0.000019 | +99.98% |
| 2026-09 | 118 | 65 | 0 | 0.000000 | 0.000018 | +99.09% |
| 2026-10 | 140 | 123 | 1 | 0.000096 | 0.000112 | +14.63% |
| 2026-11 | 173 | 149 | 2 | 0.002818 | 0.003082 | +8.57% |
| 2026-12 | 187 | 187 | 7 | 0.059026 | 0.067975 | +13.16% |

Unweighted class counts in display order: 2029, 164, 110, 349, 305.
Distinct dates per class in the same order: 532, 61, 48, 75, 63.

[Machine-readable coverage and results](rolling.json)

## Conditional rain intensity

On 839 previously observed archive targets across 32 wet dates, the expanded intensity mix had RPS 0.0046457 and the fixed mix had 0.0045313. Relative skill was -2.52% (paired two-day 95% interval -4.56% to -0.27%). Very light and Light outcomes occurred on 21 and 15 dates.

Both predictions retain the same frozen calibrated-growth probability of a measurable wet minute. The first distributes it among wet classes by the expanding radar-bin table. The comparator uses wet-class proportions from the original two training panels. Verification starts January 2026, after all original fitting dates. February and November 23–December 6 are excluded, including input and verification windows crossing their boundaries. These dates support exploratory historical transfer. The acquisition design and two-day uncertainty calculation are the same as above.

| Month | Cases | Wet dates | Expanded mix RPS | Fixed mix RPS | Skill |
|---|---:|---:|---:|---:|---:|
| 2026-01 | 182 | 10 | 0.0108166 | 0.0105055 | -2.96% |
| 2026-03 | 200 | 12 | 0.0076877 | 0.0076383 | -0.65% |
| 2026-04 | 90 | 4 | 0.0036086 | 0.0033725 | -7.00% |
| 2026-05 | 34 | 1 | 0.0012223 | 0.0012064 | -1.31% |
| 2026-06 | 5 | 0 | 0.0000054 | 0.0000071 | +24.42% |
| 2026-08 | 3 | 0 | 0.0000055 | 0.0000072 | +24.42% |
| 2026-09 | 65 | 0 | 0.0000055 | 0.0000072 | +24.31% |
| 2026-10 | 123 | 1 | 0.0001010 | 0.0001026 | +1.62% |
| 2026-11 | 120 | 2 | 0.0051534 | 0.0050055 | -2.95% |
| 2026-12 | 17 | 2 | 0.0194261 | 0.0192785 | -0.77% |
