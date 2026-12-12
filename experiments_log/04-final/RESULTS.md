# Forecast research results for Tel Aviv

**Decision, 7 December 2026.** Keep the existing live forecast. The strongest tested challenger combines a four-pixel smoothing width with an advected correction for the most recent storm growth or decay. It gained 0.0230 weighted 15-minute CSI on selection and 0.0120 on the independent eight-week winter archive. Its paired 95% interval for the independent gain was −0.0027 to +0.0414. This missed the registered requirement for a positive lower bound. All other primary gates passed. We ended the comparison with this single frozen finalist.

## Independent results

2 February through 29 March 2025 supplied 185 of 223 scheduled starts, with observations on 56 calendar days and 15 central wet days. The originally reserved 2023–24 dates yielded zero complete cases. We specified the replacement before scoring either new finalist. The independent challenger beat the incumbent in eight of the eleven two-day blocks with observed central rain at the 15-minute horizon.

| Minutes after radar scan | Live model CSI | Challenger CSI | Change | Paired 95% interval for change |
|---:|---:|---:|---:|---:|
| 5 | .7165 | .7165 | .0000 | .0000 to .0000 |
| 10 | .6746 | .6746 | .0000 | .0000 to .0000 |
| 15 | .5942 | .6062 | +.0120 | −.0027 to +.0414 |
| 30 | .4575 | .4821 | +.0247 | +.0064 to +.0529 |
| 60 | .2644 | .2808 | +.0165 | +.0023 to +.0382 |

The intervals use 2,000 paired two-day resamples. They are per horizon. Only the 15-minute interval governed the promotion decision. In central Tel Aviv at 15 minutes, false alerts fell from 618 to 588 and misses rose from 407 to 413. At 30 minutes the challenger caught 111 additional wet pixels with 57 additional false alerts. The home pixel had six wet observations at 15 minutes. Both models caught all six and issued one false alert.

## Warning after a delayed scan

The local logger's median scan age during this check was about 11 minutes. We therefore also tested exact archived targets 20 and 25 minutes after the scan. Each horizon had 203 eligible starts. The scores also matched on the stricter 182 starts with all eleven scans. Weighted CSI improved from .5443 to .5580 at 20 minutes and from .4967 to .5135 at 25. Central CSI improved at both leads. At home the challenger added one false alert at 20 minutes and matched the incumbent at 25. These archived targets approximate delivery-time warnings. There were too few matched live records to estimate street-level accuracy.

[Final decision](../../research/04-combination/verdict.json) · [Complete error counts](metrics.json) · [Exact 20/25-minute results](../../research/04-combination/warning-time.json) · [Independent archive](../../research/04-coverage/fallback/REPORT.md) · [Finalist registration](STEERING.md)

## What the comparisons measure

All alerts predict a later visible IMS radar echo. Radar pixels are the unit for hits, false alarms and misses. The primary score is the critical success index, hits divided by hits + false alarms + misses. The central 10 km square contributes 60% and the rest of the 40 km square contributes 40%. We judge paired improvements on weather days because neighboring pixels share storms. A street-level rain observation would be a separate source of truth.

## How the experiments changed the forecast

| Experiment | Change in weighted 15-minute CSI on four selection weeks | Finding |
|---|---:|---|
| Fixed geographic shift | −0.0037 | The optimal development offset reversed. 42% of central misses were within two radar pixels of a forecast echo. |
| Correction using the last observed displacement | +0.0051 | The 95% interval crossed zero. |
| Blend of two optical-flow estimates | +0.0048 | A different velocity estimate produced a small gain. |
| Increase translation speed by 15% with tuned alerts | −0.0084 | Development gains reversed on selection. |
| Recent growth correction with narrow smoothing | +0.0058 | The separate February 2026 test gained 0.0108, but its interval crossed zero and usable coverage was 65%. |
| Broader smoothing by lead | +0.0119 | The independent January 2025 score fell 0.0201. The wider model issued fewer false alerts and missed more wet pixels. Only three central wet days were available. |
| Broad footprint when at least 5% of the current grid showed rain | +0.0131 | This rule outperformed a footprint chosen from the previous forecast's fit. |
| Moderate smoothing with recent growth correction | +0.0230 | Selected for the final eight-week comparison. Five- and ten-minute results matched the incumbent. |

Fit dates were 24 November–21 December 2025 (543/670 starts). The same selection dates, 22 December 2025–18 January 2026 (580/670), informed several rounds, so their scores can overstate gains. Each independent archive used a frozen model. Full per-lead, central and home results are in the linked evidence.

## Probability and spatial calibration

At 15 minutes, a shared calibration and a two-zone calibration were indistinguishable on selection. The frozen two-zone mapping reduced weighted probability error on selection, but its reliability gap widened in both independent winters. On the February–March 2026 sample it reduced central misses by 50 while adding 120 false alarms. At 60 minutes all three periods had lower Brier scores, with a small and uncertain improvement in the January 2025 sample. These results support keeping the CLI's categorical alert. [Calibration study](../../research/03-calibration/README.md)

## Evidence and methods

[Motion and growth trials](../../research/02-results/verdict.json) · [Displacement trials](../../research/03-displacement/README.md) · [Alternative velocity estimates](../../research/03-motion/selection.json) · [Wide smoothing confirmation](../../research/03-multiscale/verdict.json) · [Storm-specific choice](../../research/04-adaptive/README.md) · [Combined finalist](../../research/04-combination/README.md)

The pySTEPS and rainymotion papers describe radar extrapolation and the motion methods behind these comparisons. [Pulkkinen et al.](https://gmd.copernicus.org/articles/12/4185/2019/) · [Ayzel et al.](https://gmd.copernicus.org/articles/12/1387/2019/)
