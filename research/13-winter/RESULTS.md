# Winter transfer and bounded radar adjustments

## Fifteen-minute model selection

A five-percentage-point limit on the departure model’s adjustment produced the lowest Brier error so far on the fixed 788-forecast selection panel, 0.010301. Calibrated growth scored 0.010440 and the unbounded challenger scored 0.010512. Relative to growth, the selection gain was 1.33% (paired 95% interval −0.71% to +2.51%). The bounded model reduced log loss from 0.04465 to 0.04177. For the twelve first wet minutes after a half-hour dry spell, it raised Brier from 0.727 to 0.756.

The experiment compared limits of two and five percentage points, a stricter limit on increases, and a learned blend without a binding cap. It set shrinkage using chronological development predictions and froze all coefficients before selection. At +5, +10, +15, +30 and +60 the respective gains over growth were 2.44%, 3.07%, 1.33%, 0%, and 0%. The fitted blend used growth alone at the last two leads. On the January 12 dry target that motivated this round, the cap reduced the upward correction from 15.3 to 5 points. On the March 7 dry target, the harmful 4.1-point increase fell below the cap.

| Reused historical period | +15 Brier improvement over growth |
| --- | ---: |
| February 2026 | −0.31% |
| Late autumn 2026 | +1.12% |
| March 2025 | −4.50% |
| April–May 2026 | −1.60% |

Keep calibrated growth as the +15 research champion. All four seasonal paired intervals included zero. The new low on the progress chart describes model selection. [Selection and transfer scores](bounded-results.json) · [Frozen model](bounded-lock.json)

## Five-minute winter transfer

The separate +5 experiment evaluates the original, unbounded departure model. Its 4.88% selection improvement motivated this test. It uses an eight-week historical period from Jan 5 to Mar 1, 2025, between the two development periods. Earlier studies used some of these dates for radar echo verification. We kept every wet target, sampled dry minutes with known probabilities based on earlier gauge activity and missingness, and retained a separate weather-independent three-hour schedule. The risk proxy for dry sampling was the delayed gauge history. The two panels share dates and can share cases. [Sampling and decision rule](PROTOCOL.md)

A live IMS request at 00:13 Jerusalem time returned a latest usable gauge observation aged 28.8 minutes. History ending 20 minutes before issue was unavailable at that request; the preceding two snapshots supported it. Five minutes later the newest observation had advanced ten minutes and was 23.3 minutes old, still too old for the assumed input. The retrospective scores assume a 20-minute gauge delay. They do not measure service performance with actual receipt timestamps. [First receipt](../11-gauge/receipts/20261208T001347.json) · [Second receipt](../11-gauge/receipts/20261208T001804.json)

The gauge archive provided a target for 16,110 of 16,111 eligible five-minute clock times. We retained all 154 measurable wet target minutes across 16 dates before checking radar. A label-quality check found that summed one-minute readings matched the IMS ten-minute product in all 7,942 comparable intervals, including 207 wet intervals. Another 122 intervals lacked complete data. This checks accumulated amounts and block alignment; it cannot resolve timing differences within a ten-minute block. [Gauge cross-check](gauge-audit.json)

| +5 winter panel | Paired / planned | Wet minutes / dates | Brier change versus growth |
| --- | ---: | ---: | ---: |
| Weighted wet and dry sample | 532 / 570 | 147 / 16 | 4.62% worse (95% interval 11.87% worse to 7.42% better) |
| Fixed three-hour schedule | 408 / 447 | 2 / 2 | 6.90% better (95% interval 32.53% worse to 21.32% better) |

The frozen +5 model failed its winter transfer rule. On the weighted panel its Brier was 0.009299 versus 0.008888 for growth, and 6.74% worse than calibrated live radar. Gains on wet targets (+0.000619 overall Brier contribution) were smaller than losses on dry targets (−0.001030). Including unsupported radar cases with the same development-climatology fallback for each model still gave the challenger 4.39% higher error than growth. The fallback is an evaluation scenario. [Availability audit](coverage.json)

On February 12 at 13:05 the gauge read zero. The radar trend raised the probability from 47.5% to 56.6%. The gauge recorded 0.1 mm two minutes later. This dry case had weight 60 and accounts for about 91% of the net loss on the weighted sample. Omitting the entire date flips the sign of the comparison. The estimated sampling-only standard error of the absolute Brier gain was 0.000442, larger than the observed loss of 0.000411. It measures uncertainty from sampling dry targets separately from the paired two-day intervals. Both designs keep the original outcome and all eligible observations.

The open question is whether the trend correction has the right sign near shower boundaries and whether any gain survives more precise dry-minute verification. A denser outcome-independent replay on a predeclared winter period can reduce the influence of individual weighted observations. A development comparison can select shrinkage across held-out storms before testing on another period. The winter panel is now a used historical test. [Both panels, paired intervals and example sequences](scores.json)
