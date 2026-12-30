# Which part of wet-center spatial training helps?

[One Coast dataset](../coast-history/SPLITS.md) supplies all matched rows. **Benchmark** identifies the 561 issues used for model selection. **Cutoff fit** identifies the 656 issues used for fitting rain decisions. Scores on those rows are diagnostic.

**Retire #68 and #70 as serving candidates. Advance the quarter-weight mean model through +30 to serving verification on the agreed RPS criterion. Keep v7 active.** This is a research result. The new fits have no production export, parity test or Jetson timing. No forecast, threshold, label or approval rule changed.

[Protocol](PLAN.md) · [Paired contrasts](contrasts.json) · [Complete aggregate results](results.json)

## Decision

The best benchmark score comes from giving a wet window with a dry middle minute one quarter of its ordinary training weight. Keep full weight when the middle minute is wet. Train on the five-minute mean rate, convert to the common peak classes and use this spatial distribution at +15 and +30. Keep v7 at Now and +60 and keep all v7 rain probabilities. The center reading is historical training information only. No forecast needs a future gauge observation.

This choice reduces benchmark RPS 1.74% versus v7, 1.14% versus #68 and 0.28% versus #70. Cutoff fit it improves 5.15% versus v7 and 0.59% versus #68 but loses 1.61% to #70. It reduces #70's burst penalty substantially. It still raises +15 burst error 8.92% and 9.32% versus v7. **Do not describe the benchmark winner as a fix for short downpours.**

The clearest alternative for that experience trains on every wet window and shifts predicted peak-class probabilities toward the class frequencies in the wet-center subset. Through +30 it improves on the earlier center-only finalist in overall, Heavy+ and burst RPS for both roles. It raises dry-window error and overestimates Heavy+ among wet windows. The analogous mean model offers a middle ground. Neither earns first place under the agreed ranking. No configuration beats #70 overall and v7 on bursts for both roles.

## Locked comparison

Each pair below gives **benchmark / cutoff fit**. All numbers are losses. Lower is better. Only the first number in the overall column ranks models. The other columns describe future anchors and do not determine eligibility.

| Model | Overall RPS | Burst RPS | Actual Heavy+ RPS | +15 burst error change vs v7 |
|---|---:|---:|---:|---:|
| v7 | .06534854 / .02364068 | .263283 / .238980 | .341731 / .398347 | reference |
| v7 with +15 projected radar | .06530613 / .02362081 | .264320 / .238344 | .339816 / .393256 | +1.70% / −1.24% |
| Fixed 50/50 | .06506986 / .02258997 | .279702 / .256696 | .372372 / .425826 | +10.15% / +21.01% |
| #68 | .06495160 / .02255476 | .280134 / .255832 | .369432 / .418712 | +10.86% / +19.33% |
| #70, all mean tapered | .06439279 / .02206831 | .283384 / .258725 | .366918 / .420734 | +19.24% / +28.87% |
| Center peak through +30 | .06500083 / .02339341 | .257431 / .231381 | .323149 / .380934 | −2.24% / −5.89% |
| **Quarter weight, mean through +30** | **.06421029 / .02242272** | .272002 / .244244 | .344829 / .398353 | +8.92% / +9.32% |
| Shifted mean through +30 | .06458569 / .02307161 | .260341 / .233704 | .325203 / .381505 | −0.76% / −7.45% |
| Shifted peak through +30 | .06493436 / .02336655 | .254941 / .229093 | .319418 / .378657 | −5.44% / −13.84% |
| All peak through +60 | .06476826 / **.02151277** | .299491 / .269336 | .387825 / .435123 | +19.32% / +30.53% |

**Verification.** Use the 561 benchmark issues for ranking and the 656 cutoff fit issues for diagnostics. Score the strongest three-minute mean within five complete minutes centered on each target. Dry is zero. Light starts above zero. Moderate, Heavy and Violent start at 1/24, 1/6 and 5/6 mm/min. Score the four cumulative boundaries by mean squared probability error, then average equally across Now, +15, +30 and +60. The benchmark is v3-peak3. The archived v7 predictions match exactly. All six baseline overall and burst scores match Phase 80 to 1e−10 for both roles. The pipeline returned pending approval for 71 alternatives. V7 submitted against itself ties and is rejected. Agreement with a reference score is a reproducibility check.

## Three controlled changes

The 20 main cells cross eligibility, training label and five schedules. #70 wins this grid. The expanded study adds four external references, ten conversion variants, thirty partially weighted variants, four fixed-scaling variants and four probability shifts. These total 72 forecasts. The extra 100 size-matched training fits measure sensitivity only. Keep the radar inputs, regression implementation, fit periods, occurrence and Now fixed. All mean models in the main grid use one historical conversion table estimated from all wet training rows. Peak denotes the strongest three-minute mean, never a single-minute maximum.

### Hold the schedule at full influence through +30

| Eligible training windows | Training label | Overall RPS | Burst RPS | Change in +15 burst error vs v7 |
|---|---|---:|---:|---:|
| All wet | Mean | .064464 / .022008 | .286877 / .257708 | +19.24% / +28.87% |
| All wet | Peak | .064558 / .021951 | .287743 / .258092 | +19.32% / +30.53% |
| Wet middle minute | Mean | .064609 / .023187 | .262123 / .236926 | +2.78% / +0.07% |
| Wet middle minute | Peak | .065001 / .023393 | .257431 / .231381 | −2.24% / −5.89% |

Switching to peak alone makes burst error slightly worse on all wet rows. On center-only rows it helps. This interaction changes the burst benefit of peak by 2.11 / 2.48 percentage points of v7 burst RPS. The two training labels are not interchangeable.

### Change one factor at a time

Each cell below is a **reduction** in loss as a percentage of v7's corresponding loss. Positive helps. Average matched changes with equal weight over all settings of the other two factors. Exact pairs, interactions and Heavy+ Brier are in contrasts.json.

| Change | Pairs | Overall | Burst | Actual Heavy+ |
|---|---:|---:|---:|---:|
| All wet → wet center | 10 | −0.58 / −4.86 | +8.59 / +9.82 | +10.43 / +8.87 |
| Mean → peak | 10 | −0.28 / −0.28 | +0.83 / +1.15 | +0.75 / −0.03 |
| Taper → through +30 | 4 | −0.001 / +0.022 | −0.47 / +0.25 | +0.32 / +0.30 |
| +15 only → through +30 | 4 | +0.23 / +1.02 | −1.64 / −0.08 | −0.15 / +0.69 |
| Through +30 → through +60 | 4 | −0.34 / +0.60 | −1.97 / −1.55 | −2.17 / −0.04 |
| Taper → half taper | 4 | −0.30 / −1.63 | +1.93 / +1.84 | +1.32 / +0.95 |

The weights on spatial intensity at +15/+30/+60 are 1/0/0, 1/1/0, 1/1/1, 1/0.5/0.25 and 0.5/0.25/0.125. Only the last reduces +15 influence. The remainder always goes to translated v7. Full influence through +60 gives the lowest cutoff fit score with all-wet peak training but fares poorly on bursts. Choosing a different winner per panel or horizon would reuse the answers.

### Account for the gap between the two earlier finalists

Start at #70 and switch to center peak through +30 in all six possible orders. Average the contribution of each change across orders so that interactions are shared. These numbers sum before rounding and use the same positive-is-better convention. They measure differences on this replay.

| Change | Overall | Burst | +15 burst |
|---|---:|---:|---:|
| Require wet center | −0.59 / −5.30 | +9.51 / +10.08 | +19.01 / +32.61 |
| Train on peak | −0.33 / −0.31 | +0.81 / +1.11 | +2.46 / +2.15 |
| Replace taper with through +30 | −0.01 / 0.00 | −0.46 / +0.25 | 0 / 0 |
| **Total** | **−0.93 / −5.61** | **+9.86 / +11.44** | **+21.47 / +34.75** |

## What the filter changes

The center rule keeps 1,004 of 1,828 wet training rows. It keeps 426 of 453 Heavy+ rows but just 147 of 726 Light rows. Heavy+ prevalence rises from 24.8% to 42.4% by count, or 21.4% to 42.4% under the training weights. On 638 wet development forecasts, conditional four-class RPS worsens from .11729 to .15788 for mean and .12077 to .17728 for peak. This development diagnostic has a different denominator from the five-class benchmark.

At +15 among observed wet windows, the actual Heavy+ shares are 25.5% / 15.5%. Higher AUC and average precision indicate better ranking of the heavy cases among wet forecasts.

| +15 model | Mean conditional Heavy+ probability | ROC AUC | Average precision |
|---|---:|---:|---:|
| v7 | 38.3% / 38.3% | .500 / .500 | .255 / .155 |
| All mean, also #70 | 22.4% / 18.0% | .728 / .875 | .534 / .777 |
| All peak | 21.0% / 15.9% | .700 / .800 | .457 / .670 |
| Center peak | 39.7% / 33.1% | .602 / .701 | .356 / .309 |
| Quarter weight mean | 31.1% / 26.3% | .718 / .828 | .530 / .769 |
| Shifted peak | 39.6% / 32.8% | .617 / .710 | .372 / .459 |

The radar features contain useful intensity information. Restricting training raises heavy forecasts broadly and hurts +15 ranking. Three controls separate plausible explanations.

- **Size.** Draw 50 random subsets per target with the same counts at each lead as the center fit. For peak through +30, the middle 95% of burst scores is .28155–.29685 / .25265–.26570. The center score .25743 / .23138 falls below these ranges. Merely training on fewer examples did not reproduce the gain.
- **Scaling and conversion.** Hold the all-wet feature scaling and total loss weight fixed and refit on the center. Peak burst gains stay near the original at 2.19% / 3.25%. Changing only the mean conversion table to the center subset with all-wet training cuts the through +30 burst penalty from 8.96% / 7.84% to 3.49% / 2.57%. Changing both makes cutoff fit overall RPS worse than v7 at .023735.
- **Probability shift.** Keep the all-wet classifier. Multiply each conditional class probability by the ratio of weighted center to all-wet class frequency and normalize. For mean models, convert after this step. The shifted peak model improves burst RPS 3.17% / 4.14% and actual Heavy+ RPS 6.53% / 4.94% versus v7. It worsens dry RPS 4.38% / 0.70%. This intervention reproduces the burst advantage without removing training examples. It does not establish that the shifted distribution is calibrated.

## What happens to a short downpour?

A burst requires one or two minutes at Heavy+ rate and at least one dry minute. The label remains the aligned three-minute peak. Only 18 of 50 / 7 of 19 burst forecasts verify as Heavy+. An isolated .2 mm minute gives a three-minute rate of .067 mm/min and verifies as Moderate. Evaluating a stronger forecast only on real downpours leaves out false alarms.

- **Distinct events.** Those 50 / 19 forecasts cover 23 / 13 target times and three / two storm groups. Give each target time equal weight and the quarter-weight penalty remains 2.75% / 1.86%. The shifted peak gain remains 2.66% / 4.26%. The +15 comparison has only 16 / 8 cases.
- **Dry on both sides.** No aligned burst starts and ends dry. Searching within two minutes for a dry-bracketed five-minute burst yields 11 / 3 forecasts covering five / three target times. Score the original target once. At +60 the data support only earlier or aligned centers. Quarter weight increases error 4.36% / 10.72%. Shifted peak lowers it 1.48% / 0.38%, but omitting one cutoff fit storm can reverse this. There is insufficient evidence to claim a fix for the exact experience.
- **Occurrence.** All forecasts miss 25 of 50 / 6 of 19 bursts and 46 of 113 / 10 of 25 actual Heavy+ windows at current rain cutoffs. Shifted peak reduces error 7.94% / 7.46% on called bursts and 1.41% / 1.11% on missed bursts. A probability change within wet classes cannot change a rain call. Future rain F1 stays .617 / .649, onset F1 .396 / .397 and cessation F1 .475 / .447. The decision pipeline refits the same thresholds for all qualifying forecasts.
- **Other diagnostics.** Quarter weight reduces benchmark dry and wet RPS by 8.37% and 0.57%. Heavy+ Brier across all anchors improves from .054009 to .051900 benchmark and .013240 to .011350 cutoff fit, despite slightly worse RPS on actual Heavy+ forecasts. Its nine intermediate leads average .065831 / .022439 against v7 at .066538 / .023238. These are offline interpolations.

## Stability and next decision

Paired percentile intervals resample whole storm or quiet-day groups 10,000 times, eight groups benchmark and nine cutoff fit. Negative raw RPS differences favor the candidate. The quarter-weight model wins seven of eight benchmark leave-one-group-out comparisons. The eighth favors the same fit through +60.

| Difference | Benchmark 95% interval | Cutoff fit 95% interval |
|---|---:|---:|
| Quarter weight minus v7 | [−.001485, −.000082] | [−.002513, −.000015] |
| Quarter weight minus #70 | [−.000344, +.000021] | [+.000014, +.000633] |
| Shifted peak minus v7 | [−.000588, +.000267] | [−.000664, +.000113] |

For a wider sensitivity check, take the 95th percentile of the maximum absolute centered bootstrap difference across all 72 forecasts versus v7. Margins are .001129 / .002085. The quarter-weight gain .001138 / .001218 barely exceeds the first margin and falls inside the second. These observations informed earlier work. Few storm groups, overlapping windows and prior searches limit generalization. Shifted peak still beats v7 on aligned bursts, +15 bursts and actual Heavy+ after any single contributing group is removed. The exact size remains uncertain.

**Next work.** Verify the quarter-weight winner through the production predictor, intermediate forecasts, missing-input paths, Jetson latency, cutoffs and benchmark replay before deciding on activation. Use shifted peak and shifted mean as controls for a single model trained to distinguish duration and intensity. Investigate missed rain independently. Keep one public probability vector and the current ranking rule.

## Reproduction and data dictionary

Run from the checkout root. See the [Phase 80 input list](../80-tapered/README.md#reproduce) for the private files. The private Phase 80 training, matched, patch and gauge files and the benchmark local benchmark are required for replay. Keep individual forecasts local. Choose empty output directories. Read results.json and contrasts.json without private data. The export command also generates scores.csv and reliability.csv locally.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
r=research/81-wet-center
uv run --locked python research/coast-benchmark/freeze_rate.py .radar-week/eval.npz
uv run --locked --with scikit-learn==1.9.1 python "$r/models81.py" .radar-week .radar-week/fits81
uv run --locked --with scikit-learn==1.9.1 python "$r/score81.py" .radar-week .radar-week/fits81 .radar-week/scores81
mkdir .radar-week/tables81
uv run --locked python "$r/export81.py" .radar-week/scores81 .radar-week/tables81
cmp "$r/results.json" .radar-week/tables81/results.json
cmp "$r/contrasts.json" .radar-week/tables81/contrasts.json
uv run --locked --with scikit-learn==1.9.1 python -m unittest discover -s "$r"
```

In scores.csv, soft25/50/75 gives the percent of usual weight retained for off-center wet rows. Remap uses the center conversion. Fixed uses all-wet scaling and total weight for a center fit. Prior is the class probability shift. Through ends after +30. Gain is a relative reduction, delta is candidate minus reference loss. Intervals and omissions use raw deltas. Calibration uses the conditional Heavy+ probability among verified wet forecasts. Heavy_probability uses unconditional probabilities. Reliability bins use all issues per lead. Only benchmark rank is official.
