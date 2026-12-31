# Coast champion review · December 30, 2026

This comparison records the pre-promotion decision. Run these historical commands at commit `89c8654`. See the [release](RELEASE.md) for the final configuration and native replay.

**Advance coast84_motion25 for champion review.** The official comparison returns REVIEW, pending approval. The motion model improves forecast probabilities at all three future benchmark leads. Lower cutoffs explain the increase in rain detection. The proposed combination catches fewer heavy windows than the same cutoffs applied to current probabilities.

## Controlled comparison

Use the same +15, +30 and +60 decisions for each row. Current cutoffs are 55.23%, 45.22% and 39.05%. Lower cutoffs are 37.59%, 30.92% and 30.79%. Compare full precision probabilities inclusively. Motion replaces 25% of the matched Coast rain probability at each future anchor with the motion estimate. Keep the existing wet class proportions, regional fallback and Now. Hold the cutoffs fixed across each pair of probability models.

The benchmark contains 561 issues with 436 wet and 1,247 dry future forecasts. These scores count each lead separately. A Heavy+ miss means no rain signal when the observation was Heavy or Violent.

| Policy | Official RPS ↓ | Hits | Misses | False alarms | Recall | Precision | F1 | Heavy+ missed / 113 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Current | 0.06421029 | 231 | 205 | 84 | 53.0% | 73.3% | .6152 | 46 |
| Motion only | 0.06388986 | 231 | 205 | 67 | 53.0% | 77.5% | .6294 | 46 |
| Lower cutoffs only | 0.06421029 | 289 | 147 | 141 | 66.3% | 67.2% | .6674 | 29 |
| Both | 0.06388986 | 279 | 157 | 119 | 64.0% | 70.1% | .6691 | 34 |

Only the normalized five-class ranked probability score (RPS) on Now, +15, +30 and +60 determines eligibility. Weight the four leads equally. Cutoffs affect alerts only. The 0.50% reduction has a paired 95% interval of −0.000435 to −0.000081 in RPS units across 10,000 resamples of storms and dry days. Previous research used these dates for selection, so this interval omits selection uncertainty.

At the lower cutoffs, motion removes 22 false alarms and loses ten hits. Five of the lost hits on net are Heavy+. At +60, the four rows miss 25, 25, 15 and 21 of 38 Heavy+ forecasts respectively. The combined change reduces missed brief bursts from 25 to 16 of 50 across the three leads. Counting each target only once, the combined change catches 134 of 188 wet times versus 108 and flags 79 dry times versus 52.

The mean rain Brier score at the three future anchors improves from .118457 to .117128. Across all four anchors, the Heavy+ Brier score worsens from .051900 to .052031. The nine intermediate leads inherit the revised probabilities through interpolation. Each has slightly worse benchmark RPS. Their mean rises from .065831 to .066080. Equally weighting all 13 times gives .065333 to .065406, a 0.11% regression. These are diagnostics.

## Earlier archive

All 1,217 original matches combine the benchmark with 656 earlier cutoff fitting issues. They cover 604 wet and 3,047 dry future forecasts. The fitting dates make the pooled results descriptive.

| Policy | Hits | Misses | False alarms | F1 | Heavy+ missed / 138 | Unique wet caught / 301 | Unique dry flagged / 1,769 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current | 355 | 249 | 170 | .6289 | 56 | 198 | 122 |
| Motion only | 345 | 259 | 142 | .6324 | 57 | 196 | 102 |
| Lower cutoffs only | 421 | 183 | 268 | .6512 | 37 | 233 | 196 |
| Both | 414 | 190 | 241 | .6577 | 42 | 231 | 175 |

A unique target counts once if any available future lead signals rain. The combined change catches 33 additional wet times and flags 53 additional dry times. Four-anchor RPS improves from .041686 to .041249. The paired 95% interval for the F1 change spans −.034 to +.117.

On the 656 fitting issues alone, both changes add 11 hits and 36 false alarms. One storm accounts for 28 of those additional false alarms. F1 falls from .6561 to .6353. Motion alone scores .6387 and lower cutoffs alone score .6183. Four-anchor RPS improves from .022423 to .021886.

## Matches outside the December 29 storm at issue time

The history has 21,515 issue times. A paired comparison needs a complete forecast replay for both models. The later archive adds 1,271 matched issues with complete gauge coverage and on-time radar after an 87-minute gap from the earlier fit. Rebuild both models from the radar scans and archived station inputs. Verify the station publication time against each served issue. Keep the 26 later issues in the December 29 storm group at issue time separate. The other 1,245 issues contain only one wet future forecast out of 3,735. All four policies missed it. False alarms were 1, 0, 1 and 2 respectively. The intermediate RPS improves from .000142 to .000127 in this mostly dry period.

The table combines the original 1,217 issues and those 1,245 additional issues. It covers 7,386 future forecasts and excludes matches in the December 29 storm group at issue time. The final two columns count each target once.

The stricter [overlap check](../coast-history/eligibility_ledger.py) also excludes issues with any anchor target in that storm. Four additional issues meet this rule. All their future targets were dry with no alerts. Removing them leaves 2,458 issues covering 302 distinct wet and 4,088 distinct dry times. Hit and false alarm counts remain identical.

| Policy | Hits | Misses | False alarms | Recall | Precision | F1 | Heavy+ misses | Wet caught / 302 | Dry flagged / 4,096 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Current | 355 | 250 | 171 | 58.7% | 67.5% | .6278 | 56 | 198 | 123 |
| Motion only | 345 | 260 | 142 | 57.0% | 70.8% | .6319 | 57 | 196 | 102 |
| Lower cutoffs only | 421 | 184 | 269 | 69.6% | 61.0% | .6502 | 37 | 233 | 197 |
| Both | 414 | 191 | 243 | 68.4% | 63.0% | .6561 | 42 | 231 | 177 |

Combined F1 improves by .0283. The paired 95% interval spans −.0363 to +.1144. Four-anchor RPS falls from .020736 to .020486. Motion with lower cutoffs saves 20 distinct false alarms at the cost of two distinct wet targets versus lower cutoffs alone. Within the separate 26 shared-storm issues, both current and motion alone miss all seven wet forecasts. Lower cutoffs alone and both changes each catch two, with two and five false alarms respectively.

## Full timeline and readers

The nine intermediate cutoffs follow the Phase 74 fitting schedule with all 1,217 original matches plus 126 eligible December 29 issues. These 1,343 issues include the benchmark, so intermediate and whole-timeline alert scores describe the fit. The three future anchor cutoffs exclude the benchmark and use 782 issues. Four of those nine cutoffs increase. Across the nine intermediate benchmark leads, both changes lose 32 hits and remove 39 false alarms. F1 falls from .7108 to .7060. Over all 12 future leads, the combined change adds 16 hits and removes four false alarms on the benchmark. Across the 2,462 matches outside the storm at issue time it adds 22 hits and ten false alarms.

| Twelve future leads | Benchmark F1 | Outside storm at issue time F1 |
|---|---:|---:|
| Current | .6910 | .6700 |
| Motion only | .6867 | .6645 |
| Refit only | .6922 | .6681 |
| Both | .6975 | .6742 |

The staged Python and Worker readers agreed on class probabilities, rain signals and thresholds for 15,821 predictions across 1,217 single-cell snapshots. This check temporarily binds the candidate model and policy, including the Python class vocabulary. Production still uses the released model. The radar library warned of singular matrices during outlier detection in the added replay. All 1,397 scheduled reconstructions completed. The 126 December 29 motion estimates matched the earlier projection at all three anchors.

## Sensitivity to cutoff fitting

The earlier December 29 analysis changed the fitting data or refit the policy for each model. Those rows answer a different question from the fixed-cutoff comparison. For example, refitting current probabilities on the 656 earlier issues plus 126 eligible December 29 issues produces 39.53%, 39.54% and 39.05%, with benchmark F1 of .6471. Fitting motion on only the original 656 produces 49.00%, 43.95% and 40.69%, with F1 of .6376. Only the combination uses the motion model with its own expanded fit.

Dropping each of the nine earlier storm or dry-day groups in turn, exclude all issues within 87 minutes of the held-out group from fitting. Pool the held-out predictions. F1 rises from .5305 to .5738 with the combined change, but the expanded +30 cutoff varies from 9.72% to 35.42%. These retrospective fits include the later December 29 storm. They do not measure forward performance.

As a sensitivity check, adding all 1,271 later issues to the 782 fitting rows leaves +15 and +30 unchanged but moves +60 from 30.79% to 21.58%. On the benchmark this adds another 37 hits and 48 false alarms, all at +60. The 2,053-row fit includes the shared storm group. It remains a separate diagnostic pending a decision on eligibility. The four main rows always use the original fixed policies.

## Release scope

Keep the candidate offline pending explicit approval of the model, expanded cutoff data and policy. The review does not change the frozen benchmark, training sets or live forecasts. A release must supply the anchor motion inputs, register the predictor, coordinate model IDs, storage key, class names and policy across readers and publisher, refresh the frozen reference, and complete review, CI and serving checks. Preserve the regional Now and grid policy.

## Reproduce

Start from the private inputs and outputs of the December 29 replay. DIRECT is the Phase 82 direct replay. EXPERTS contains the original occurrence audit timeline inputs. WEEK is the December 28 archive. OUT contains the December 29 results. BENCH contains the registered benchmark directory. Use a fresh private WORK directory for the added replay. Keep raw forecasts outside Git.

```sh
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
r=research/84-dec29
uv run --locked python "$r/replay_review.py" "$HISTORY" "$WEEK" "$OUT/coast-dec29.npz" "$WORK/extra.npz"
uv run --locked python "$r/review84.py" "$HISTORY" "$DIRECT" "$MOTION" "$EXPERTS" "$OUT" "$WORK/review" --data "$BENCH" --week "$WEEK" --extra "$WORK/extra.npz"
uv run --locked python "$r/readers84.py" "$WORK/review"
uv run --locked --with plotly==7.2.0 python "$r/report84.py" "$WORK/review" "$WORK/champion-review.html"
uv run --locked python -m unittest discover -s "$r"
```

MOTION is the motion.npz from the December 29 replay. The review checks original schedules, class masses, full precision cutoffs and the actual decision submission. Omit both --week and --extra to reproduce only the original 1,217 matches. The reader check requires the full review and Bun.
