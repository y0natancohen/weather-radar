# Which weather sources help at training and inference?

Use radar and delayed local and neighboring gauge readings as the first benchmark for a known location. With every eligible feed available, that combination scored better than both radar alone and the all-source tree in both historical seasons. Personal gauges were most promising as extra training locations. The strongest evidence for an immediate benefit from connecting new feeds came from the municipal network, which improved 11 of 12 station scores in a one-storm test.

## The three inference conditions

The scores below are active-weather Brier loss. Lower is better. The same 15,517 Nov–Dec and 10,310 March station–lead forecasts were scored in every row. The two seasons had 4,222 and 2,210 wet forecast outcomes respectively. In the temporary outage replay the model had seen the station's labels during training. In the strict replay each destination was absent throughout fitting as both predictor and label. Other stations supplied the training data and current gauge readings.

| Inputs and training | Nov–Dec | March |
|---|---:|---:|
| Known site, radar alone | 0.16109 | 0.11471 |
| Known site, radar + local and neighboring gauges | **0.15468** | **0.11197** |
| Known site, all source families | 0.16015 | 0.11563 |
| Same all-source fit, local station offline | 0.16455 | 0.12019 |
| Strict station holdout, fold-specific radar alone | 0.15959 | 0.11339 |
| Strict station holdout, all remaining source families | 0.15775 | 0.11460 |

Losing the local station from the same all-source fit cost 0.00440 and 0.00456. The strict case has a different fitted model for each destination. Its score can beat the pooled known-site fit even though it has fewer available sources. Against the fold-specific radar baseline, holding a station out and using the remaining source families improved Nov–Dec by 0.00183 and worsened March by 0.00121. The remaining sources helped at +60 in both seasons. [Holdout scores by station and lead](e03.json)

## Ten completed experiments

| # | Role tested | Result |
|---|---|---|
| [1](e01.json) | Official gauges as training and evaluation labels only | Radar with no gauge inputs beat the training wet-frequency baseline, 0.25512 → 0.16109 in Nov–Dec and 0.20161 → 0.11471 in March. Hiding every gauge at inference changed zero predictions. |
| [2](e02.json) | Gauge history as an additional predictor | Local-only and neighbor-only additions each beat radar alone on the active panel in both seasons. Combining them reduced loss by 4.0% and 2.4% against radar. Across all 41,808 and 71,062 verified forecasts, radar scored 0.06306 / 0.02346 and radar plus gauges scored 0.06052 / 0.02299. |
| [3](e03.json) | Physical station removed from all training labels and inputs | Rotating each of five stations out gave the strict scores above. Relative to radar alone, the all-source model helped at +60 and lost at +15 in both seasons. |
| [4](e04.json) | Geographic transfer of training labels | Keeping 107,733 training issue/lead keys identical, switching from Kfar to Coast training data improved radar-only forecasts at Kfar from 0.19055 → 0.17434 and 0.13745 → 0.12728. Switching from Coast to Kfar training data worsened Coast forecasts from 0.15579 → 0.16792 and 0.12617 → 0.13689. Radar patches moved with the training location as well. This compares two geographically distinct training sets, not instrument accuracy. |
| [5](e05.json) | One named live donor, same fitted model | Exposing Coast readings at Kfar reduced loss by 0.00856 / 0.00524. Exposing Kfar readings at Coast reduced loss by 0.00558 in Nov–Dec and increased it by 0.00041 in March. Destination data stayed out of fitting. The donor was available on every active case. |
| [6](e06.json) | Random masking at training versus real availability at inference | Mask training improved known-site outage scores to 0.16013 / 0.11781, from 0.16455 / 0.12019. It worsened full-input scores to 0.16222 / 0.11717 and had mixed effects at permanently unseen stations. Use the unmasked fit as the full-input benchmark and the mask-trained fit as an outage candidate. |
| [7](e07.json) | All-source forecasts used as extra training targets for a smaller student | Adding 50% temporally out-of-fold teacher supervision increased loss from 0.15500 → 0.16428 and 0.11049 → 0.11907. Both students had the same 120,000 training rows and radar-plus-gauge inference features. Hard measured labels also won when infrared was missing. |
| [8](e08.json) | Future radar echo as an auxiliary training target | With 60,000 identical training rows and a two-seed shared-layer model, adding future echo improved known-site scores from 0.18007 → 0.16824 and 0.13759 → 0.12726. On strict holdouts it improved 0.17784 → 0.17282 and 0.13564 → 0.13000. An equal-size gauge-only sample drawn from the wider archive scored 0.16730 / 0.12273 on strict holdouts, beating the auxiliary model both times. Only 309,510 of 424,806 pooled rows had both future radar scans. Retain gauge labels on radar-missing dates. |
| [9](e09.json) | Municipal stations used first as independent verifiers, then as live neighboring inputs | With frozen radar-plus-gauges weights, exposing municipal peers improved active Brier from 0.11643 → 0.11398 on 4,938 forecasts, and all-schedule Brier from 0.06571 → 0.06438 on 9,477. Eleven of 12 station means improved. No municipal data entered fitting, and the target gauge stayed hidden in each replay. |
| [10](e10.json) | Personal stations as extra labels, as predictors, and as both | On the two-day official-gauge transfer test, extra personal labels produced the best of the four scores, improving both Coast and Kfar. The role comparison and fixed-model inference check appear below. |

## Personal stations as training labels versus live feeds

These are strict held-out official-gauge forecasts on December 7–8. Personal stations report at 15-minute intervals, so this experiment has a 15-minute rain window. Its scores belong to a different target and event mix from the main table. The first two columns include every eligible forecast. The final column requires at least one usable personal input and uses the same cases for all arms.

| Personal data used | All 3,408 verified forecasts | 1,861 active forecasts | 1,828 active with personal input available |
|---|---:|---:|---:|
| Neither role | 0.05417 | 0.08837 | 0.08697 |
| Predictors at fit and inference | 0.05354 | 0.08762 | 0.08615 |
| Extra training labels only | **0.04946** | **0.08138** | **0.07996** |
| Extra labels and predictors | 0.05062 | 0.08344 | 0.08207 |

The recovered archive supplied 3,075 observed personal-gauge intervals, 382 wet, and 9,213 additional lead-specific training examples after boundary checks. That treatment changes the number of labels, their geography and their distribution. The narrower test of inference value kept the both-role model fixed. Revealing the live readings improved the two-site mean only from 0.08223 to 0.08207 on available active cases. Coast worsened and Kfar improved. [Coverage, pairing and input switches](e10.json)

## Which individual source families mattered?

The table shows the **increase in loss when a family is removed**. Positive values favor including the family. The first two columns train a fresh model without the family. The second pair masks the family only at inference in the same fitted tree. This measures how the tree handles an outage, which can differ considerably from what a model trained without the family can do.

| Source family | Refit Nov–Dec | Refit March | Outage Nov–Dec | Outage March |
|---|---:|---:|---:|---:|
| Radar | +0.0286 | +0.0504 | +0.0681 | +0.0729 |
| Station surface weather | +0.0007 | +0.0052 | +0.0593 | +0.0578 |
| Local gauge history | −0.0006 | +0.0014 | +0.0002 | +0.0016 |
| Neighbor gauge history and geometry | −0.0010 | +0.0004 | −0.0022 | −0.0022 |
| Airport reports | −0.0005 | +0.0001 | +0.0005 | −0.0001 |
| Satellite infrared | +0.0007 | −0.0001 | +0.0001 | 0.0000 |
| Upper air | −0.0003 | +0.0016 | 0.0000 | 0.0000 |
| Day-ahead numerical forecast | −0.0015 | −0.0022 | +0.0081 | +0.0051 |

Radar and surface weather were the two families with positive refit gains in both periods. Day-ahead forecasts reduced skill in both refit comparisons for this all-source model. Other source effects depended on the season and which inputs the model already had. For example, adding neighboring gauges to radar alone helped in both seasons, while removing neighboring-gauge columns from the larger all-source tree gave mixed results. March had zero usable infrared and upper-air observations. Refit differences there arise from changing the training model, and cannot measure the value of a live March observation. These are feature-family comparisons. Removing a physical station also removes its surface measurements. [Source availability and full-schedule results](source-families.json)

A separate check kept station histories eligible as predictors while removing each target station's own training labels. With the target feed hidden at inference, including its historical labels improved mean loss from 0.17197 → 0.16455 and 0.12582 → 0.12019. With its feed visible, including those labels slightly worsened the mean in both seasons. Each policy uses the same training budget with a new sample drawn from the eligible rows. [Station-label comparisons](station-labels.json)

## Scope

The main results are historical. Nov–Dec and March were inspected in previous studies. The 12 municipal gauges represent one contiguous storm. The personal-gauge pilot trained on observations before December 7 and evaluated only December 7–8. Its native endpoints can precede the aligned five-minute grid by one minute. The five long-history gauges supply broader seasonal coverage. Input clocks use the historical publication allowances described in phase 47. No serving model was changed.

[Repeat instructions](README.md) · [All paired comparisons with sample counts](comparisons.json) · [Protocol](PROTOCOL.md)
