# Does stronger radar echo improve the +15-minute rain probability?

Keep calibrated radar growth. On the fixed Tel Aviv Coast selection panel, the intensity challenger increased Brier error by 0.36%. The 95% paired two-day bootstrap interval for the increase was 0.08% to 0.53%. All 788 supported forecasts were paired, including 120 wet target minutes on ten dates. This comparison addresses the single gauge minute ending 15 minutes after a request made with a ten-minute-old scan.

The experiment used the most recent archived IMS palette rank, the apparent motion from three available radar frames, and the frozen growth probability. We compared the local rank, the rank transported forward 25 minutes, both together, and the transported rank divided by the smoothed echo fraction plus 0.1. The reconstructed echo fractions matched the archived values across all 2,477 scans. Rank measures position on the IMS color scale. We did not convert it to a physical rain rate.

We fitted a regularized adjustment to the incumbent's log odds on the older 960 development scans. The four adjustments all lost on the 729 later development scans. The normalized transported rank came closest. We refitted it on both development periods, then scored that one challenger on selection. The incumbent itself had previously been calibrated on pooled development data.

| Probability model | Development Brier | Selection Brier |
| --- | ---: | ---: |
| Frozen growth | 0.017170 | 0.010440 |
| Transported rank | 0.017191 | |
| Local rank | 0.017719 | |
| Both ranks | 0.017372 | |
| Normalized transported rank | 0.017185 | 0.010477 |
| Calibrated live radar | | 0.010791 |

The refitted coefficient was negative. On selection, lowering probabilities gained 0.000044 Brier on dry observations but cost 0.000082 on wet observations, expressed as contributions to the overall weighted mean. On December 28 at 08:20 the gauge measured 0.4 mm and the adjustment lowered the forecast from 54.5% to 52.9%. Selection failed the gate for replication.

## What the largest errors look like

For each of the incumbent's 20 highest-probability forecasts that verified dry, the gauge recorded rain at least once in the five minutes before or after the target. The same held for all 20 dry observations with the highest sampling-weighted error. For example, on January 9 at 14:20 the gauge measured zero while both adjacent minutes recorded 0.1 mm. Across all 668 sampled dry targets, 168 had a nearby wet minute, or 3.52% after sampling weights. For 15 of the 20 lowest-probability forecasts that verified wet, at least one neighboring minute was also wet. These windows describe the errors after the fact. The original single-minute labels and scores are preserved.

Next experiment: use only information received by issue time to model the recency and spacing of previous measurable gauge increments. Compare it against frozen growth and the existing delayed-gauge challenger, including a separate check on first rain after a dry spell. The existing delayed-gauge implementation maps missing history to zero. Include a missing-history indicator or restrict the paired comparison to observed readings, and publish coverage for either choice. Archived measurement timestamps alone do not establish when readings arrived. The timing diagnosis alone does not establish that past increments improve forecasts 15 minutes ahead.

[Model scores and individual traces](scores.json) · [Neighborhood counts and traces](gauge-context.json) · [Feature extraction](extract.py) · [Evaluation](score.py)
