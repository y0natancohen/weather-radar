# Why the Coast forecast misses rain during Heavy+ events

[One Coast dataset](../coast-history/SPLITS.md) supplies all matched rows. **Benchmark** identifies the 561 issues used for model selection. **Cutoff fit** identifies the 656 issues used for fitting rain decisions. Scores on those rows are diagnostic.

30 December 2026 · Offline retrospective · Base `6370e25` · Keep the released champion and cutoffs in place pending review.

[Protocol and expected effects](PLAN.md) · [Pipeline diagram, training and display](ARCHITECTURE.md) · [Expert audit](EXPERTS.md) · [Radar and displacement](RADAR.md) · [Motion extension](EXTEND.md) · [All comparisons](TABLES.md) · [Reproduction](REPRODUCE.md)

## What I would change first

**Build the next occurrence experiment around the hour forecast for rain that starts after a dry issue.** Of 30 missed Heavy+ hour forecasts, 24 started from a verified dry issue window. Only three were still dry in the window immediately before the heavy target. By then, shorter forecasts often had a chance to see the rain. Neither observed state is a valid hour-ahead input.

The system usually assigned some risk. At +60, 27 of 30 misses had at least 10% rain probability. Only four lay within five percentage points of the 39.05% decision cutoff. In 25 cases **both** final experts fell short. Every convex mix of their existing probabilities would miss those 25 at the same cutoff. A stronger regional weight helps a few real cases but cannot address most of the problem.

The hour forecast also has less useful evidence. On the same 21 Benchmark heavy targets with all three leads, a fixed motion projection found an echo at Coast 17, 14 and nine times. The actual system signaled rain 18, 17 and 11 times. Projecting 70 minutes from a radar sequence spanning only 15 minutes leaves substantial uncertainty about arrival, development and decay. The replay identifies spatial and timing errors consistent with the misses. It cannot count physically inevitable failures.

There is recoverable information. A 50/50 station and regional mix at +60 alone recovered **three Benchmark misses with nine fewer false alarms**. On cutoff fit rows it recovered one and lost one, with five new and five removed false alarms. It added no previously uncovered rain episode across the three future anchors. A shared motion challenger improved RPS for both roles but recovered **zero** misses at the released cutoffs. No tested intervention established repeatable Heavy+ recovery with little false-alarm cost.

**A separate product issue warrants immediate design review.** The rolling browser displays probabilities on interpolated minutes but omits decision labels. None of 49 observed local quarter-weight snapshots arrived in its issue minute, the only minute when the exact +60 row would appear. Test a persistent indication of the next already-published positive target, with existing freshness and expiry controls intact. This cannot repair any of the 56 archived negative decisions.

## Evidence and exact reproduction

Remote main was the PR #75 merge. Only RESEARCH_TODO changed after PR #73. The configured and recently archived champion was `quarter82_spatial`, predictor `station_grid_quarter`. The [release](../82-quarter/RELEASE.md) changed conditional intensity and refitted decisions. All 15,821 direct wet probabilities reconstructed exactly. Each grid quartet matched the historical scan bytes. The [panel checks](occurrence_data.py) compare original keys, all anchor labels, previous windows, probabilities, both policy versions, old and native references, the release refit and archived decisions. The old replay shares identical arrays with the direct replay. Both copies of the direct replay have the same file hash.

Use [v3-peak3](../coast-benchmark/DECISIONS.md) throughout. For each target, [rain_target](../rain_target.py) requires five complete nonnegative minute-ending depths at −2 through +2. The maximum rolling three-minute sum times 20 gives mm/h. Positive starts Light. Inclusive Moderate, Heavy and Violent boundaries are 2.5, 10 and 50 mm/h. Use the implementation's decimal tie handling. One 0.1 mm tip alone produces a peak of 2 mm/h. A 0.2 mm minute is Heavy by minute rate but alone produces a Moderate three-minute peak of 4 mm/h. The observation cadence limits inference about sub-minute duration.

All complete five-minute totals and peak rates agree on occurrence. Historical station specialists used a wider −4 through +5 target. On complete Benchmark +60 comparisons the wider target adds 33 positives in 539 rows. On cutoff fit rows it adds 19 in 651. That can reward timing errors during training. It never turns a present Heavy+ window into a negative. Neither missing minutes nor a target migration explains these misses.

| Issue role and model | Issues | Four-anchor RPS ↓ | Future wet F1 | Missed Heavy+ | Missed bursts |
|---|---:|---:|---:|---:|---:|
| Benchmark translated v7 | 561 | .06534854 | .6168 | 46/113 | 25/50 |
| Benchmark release | 561 | .06421029 | .6152 | 46/113 | 25/50 |
| Cutoff fit translated v7 | 656 | .02364068 | .6488 | 10/25 | 6/19 |
| Cutoff fit release | 656 | .02242272 | .6561 | 10/25 | 5/19 |

The sole ranking score averages four cumulative boundary Briers per forecast, then gives Now, +15, +30 and +60 equal weight. The decision counts pool the three future anchors with each policy's direct inclusive cutoffs. The +15 refit on cutoff fit rows changed 44 hits and 15 false alarms to 47 and 17. The +30 last-bit change and unchanged +60 cutoff changed no Heavy+ calls. One Cutoff fit +60 Heavy+ hit equals the cutoff exactly. Computing the complement on these two roles produced no different future calls, but rounding or changing equality would put real calls at risk.

A burst means one or two Heavy+ minutes with a dry minute in the five. Only 18/50 and 7/19 burst pairs verify Heavy+. None of these 69 forecast windows has a dry minute at both ends. One does contain a shorter dry–Heavy minute–dry sequence inside the window. The three-minute peak for that case was Moderate. An exact match to the outdoor experience cannot be inferred from the burst count. The private viewer shows 30 minutes on either side. The +15 burst RPS change from .190003 to .206954 and .121662 to .132996 reproduces **+8.92% and +9.32%**. Conditional intensity remains a separate investigation. An occurrence correction cannot by itself establish that the system can predict a two-minute downpour.

## Which misses reflect a weak probability?

For interpretation, call a miss below 5% very low, below 10% low, and within five percentage points of the cutoff marginal. These are descriptive bands. An individual low probability verified wet need not be miscalibrated. Calibration asks whether comparable predictions verify at the stated frequency.

| Issue role | Lead | Miss / heavy | Rate | Median p on miss | Median p on hit | Below 5% | Below 10% | Marginal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Benchmark | +15 | 9/35 | 25.7% | 37.3% | 88.6% | 0 | 1 | 3 |
| Benchmark | +30 | 12/40 | 30.0% | 17.7% | 74.0% | 1 | 3 | 1 |
| Benchmark | +60 | 25/38 | 65.8% | 27.8% | 56.8% | 1 | 1 | 4 |
| Cutoff fit | +15 | 1/9 | 11.1% | 40.7% | 86.6% | 0 | 0 | 0 |
| Cutoff fit | +30 | 4/8 | 50.0% | 11.0% | 67.3% | 0 | 1 | 0 |
| Cutoff fit | +60 | 5/8 | 62.5% | 21.5% | 39.5% | 0 | 2 | 0 |

Across leads there were 41/46 and 7/10 misses at 10% or higher. None was below 1%. Benchmark miss counts in [0,5), [5,10), [10,20), [20,30), [30,40), [40,50) and ≥50 percent were 2, 3, 12, 11, 13, 2 and 3. Cutoff fit counts were 0, 3, 3, 2, 1, 1 and 0. At gaps under 5, 5–10, 10–20, 20–30, 30–40 and ≥40 percentage points, counts were 8, 9, 13, 6, 6, 4 and 0, 1, 3, 2, 4, 0 respectively.

### Counts after deduplication

| Unit | Benchmark | Cutoff fit |
|---|---:|---:|
| Future windows missed | 46/113 | 10/25 |
| Heavy target times with any miss | 31/49 | 8/18 |
| Times with no positive future anchor | 16/49 | 7/18 |
| Times with no positive lead among all available +5…+60 forecasts | 2/49 | 2/18 |
| Rain episodes with no positive anchor on a heavy target | 4/17 | 2/7 |
| Episodes with a signal on first sampled heavy target | 11/17 | 4/7 |
| Heavy storm groups with any miss | 3/3 | 2/2 |

Group consecutive positive gauge minutes into the same episode while adjacent tips are at most 15 minutes apart and all intervening minutes are known. Count episodes containing a sampled heavy target. Changing this gap to 5, 30 or 60 minutes gives detected/total of 13/21, 11/14, 8/10 and 7/9, 5/6, 4/5. Multiple bursts can occur inside an episode. The original groups remain the paired inference units. Benchmark heavy groups supplied 25/54, 17/52 and 4/7 misses. Cutoff fit supplied 7/8 and 3/17. Similar pooled rates hide different storms.

First positive available anchor for each unique target was +60, +30, +15 or none on 13, 15, 5, 16 Benchmark and 3, 4, 4, 7 Cutoff fit. Counting every five-minute prediction increases opportunities and uses different cutoffs. A positive lead in the archive does not establish useful warning time, publication or display. Some targets have only one scheduled anchor. The cutoff fit has **zero** heavy targets common to all three. The three Cutoff fit targets common to +15 and +60 were hits at both. That panel alone cannot separate lead from case selection.

## Probability quality, timing and false alarms

| Issue role | Lead | RPS | Wet Brier | Log loss | PR AUC | ROC AUC | Mean wet / actual | Cal. intercept / slope |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Benchmark | Now | .05666 | .10623 | .365 | .827 | .929 | .165 / .253 | .970 / .789 |
| | +15 | .05329 | .09176 | .301 | .817 | .916 | .245 / .244 | .036 / 1.054 |
| | +30 | .06576 | .11346 | .361 | .752 | .889 | .237 / .264 | .313 / 1.082 |
| | +60 | .08113 | .15016 | .450 | .600 | .827 | .215 / .269 | .535 / 1.145 |
| Cutoff fit | Now | .01722 | .03504 | .116 | .823 | .978 | .080 / .088 | .122 / .847 |
| | +15 | .01938 | .03650 | .129 | .781 | .969 | .120 / .088 | −.657 / 1.201 |
| | +30 | .02501 | .04806 | .160 | .655 | .958 | .113 / .095 | −.309 / 1.068 |
| | +60 | .02809 | .05453 | .186 | .394 | .920 | .122 / .073 | −.643 / 1.163 |

These descriptive logistic slopes and intercepts regress observed rain on released log odds for each role. At +60 the mean error changes sign. Increasing all probabilities to address Benchmark would amplify Cutoff fit overprediction. At +60 Brier skill against carrying Now forward was .321 and .387, and against training climatology .410 and .219. The forecast has skill. Average precision fell from .818 to .603 and .784 to .405 between +15 and +60. The roles differ sharply in prevalence. The local scores include decile reliability, resolution, uncertainty and residual from binning, average precision and trapezoidal PR area.

| Issue role | Lead | TP / FP / FN / TN | Precision | Recall | F1 | Onset F1 | Clearing F1 | Continuing recall |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Benchmark | +15 | 84 / 21 / 53 / 403 | .800 | .613 | .694 | .483 | .500 | .680 |
| | +30 | 86 / 25 / 62 / 388 | .775 | .581 | .664 | .426 | .447 | .652 |
| | +60 | 61 / 38 / 90 / 372 | .616 | .404 | .488 | .300 | .478 | .445 |
| Cutoff fit | +15 | 47 / 17 / 11 / 581 | .734 | .810 | .770 | .452 | .476 | .870 |
| | +30 | 46 / 26 / 16 / 568 | .639 | .742 | .687 | .468 | .414 | .854 |
| | +60 | 31 / 43 / 17 / 565 | .419 | .646 | .508 | .321 | .476 | .710 |

Onset means rain following a dry five-minute window. Clearing predicts dry after a wet one. At +60 the signal detected 12/41 and 9/17 rain onsets, 2/17 and 2/2 transitions from below Heavy into Heavy+, and 0/3 and 0/0 direct dry-to-Heavy+ jumps. There is no Cutoff fit denominator for the last measure. Comparing against **issue** state instead, +60 detected 23/89 and 21/35 wet outcomes starting dry, versus 38/62 and 10/13 starting wet. At +60 only 6/25 and 0/5 missed heavy cases were already wet at issue, versus 10/13 and 3/3 hits. Use these states for diagnosis only.

Within each issue starting dry with a subsequent wet transition, time the first positive signal against the first wet target across all five-minute leads. Early / exact / late / absent counts were 49 / 55 / 39 / 71 and 38 / 25 / 11 / 15. For the first heavy target after an initially sub-Heavy state the corresponding any-rain counts were 88 / 23 / 9 / 16 and 26 / 10 / 1 / 3. An earlier light shower can legitimately trigger that signal. The schedule right-censors detection at +60.

### The +55 to +60 step is partly a decision artifact

On 37 common Heavy+ targets in the benchmark, +55 issued 30 signals versus 13 at +60. Applying the **same 39.05%** cutoff yields 15 versus 13. Applying 22.53% to both yields 30 versus 29. At a common 39.05% the +15 versus +60 gap persists, 23 versus 11 of 26. The clock, features and model still differ across issues. Holding the issue fixed instead, a signal within ten minutes of +60 recovers 17/25 and 3/5 misses using each lead's own cutoff, with 52 and 35 extra dry calls. Holding the +60 cutoff fixed recovers only four and zero, with 12 and ten extra dry calls. These diagnostic bounds should not be interpreted as displacement counts.

## What the system could see

The [source audit](ARCHITECTURE.md) traces each input, target, model, missing-input path, publication gate and reader. In brief, four radar frames ending ten minutes before issue feed smoothed regional Now and the future experts. Station processing adds delayed gauge histories, pooled peers, historical corrections, available auxiliary weather and a radar motion correction. Matched +15 uses station alone. Matched +30 blends 43.0686% original Phase 64 radar, distinct from the current regional +30 gate. Matched +60 uses 28.8951% neural regional rain. It estimates transitions jointly, then adds onset and continuing-wet probabilities. Grid-only uses its own fits and cutoffs. The shared timeline averages motion and linear wet interpolation. At matched +15 and +30 only, quarter-weight replaces conditional wet shares.

**Expert suppression.** Apply each matched cutoff to every intermediate expert as a diagnostic. At +15 the station motion correction moved three Benchmark Heavy+ calls below cutoff. At +30 one Benchmark station forecast crossed before fusion. The other 15 misses across roles had neither final expert over cutoff. At +60 all five single-expert crossings were regional, four Benchmark and one Cutoff fit. Three Benchmark and two Cutoff fit station values were so low that even 100% regional at its current weight would miss. Applying the much lower grid cutoff of 16.33% to that regional expert would call 17/25 and 3/5. This difference reflects policy. The [expert tables](EXPERTS.md) show pre-motion stages, 23 internal members, neural components and missing weather fields.

**Weak or misplaced echoes.** The [radar analysis](RADAR.md) replays a fixed mask field and changes speed, direction, flow type, radius and scan age. Across 46 and ten misses, seven and zero projections showed an exact point echo. Another 27 and nine had an off-center echo within about 3 km or a point echo within ten minutes. Requiring an observed radar echo at the gauge at verification leaves **21 and seven displacement-compatible cases**. The same off-center/time pattern occurred in 438/1,163 and 180/1,714 correctly silent dry forecasts. It is evidence of a possible precursor, a poor automatic alarm rule and no proof of cell identity.

At +60, nine of 25 Benchmark misses showed a difference above five pixels between the original source location and an origin retraced using subsequent flows. Six of these nine had echo evidence at both ends. A narrower development check found strong verifying radar after two successive echo-free neighborhoods along a complete updated trajectory on **two Benchmark forecasts for a single target** and zero of six traceable Cutoff fit misses. Four Cutoff fit paths were incomplete. Changing the quiet radius from five pixels to two yields six and one flags. Twelve gives none. Growth inside existing echo, cell switching and vertical radar visibility remain unresolved. The counts overlap. Do not subtract them to estimate an unpredictable remainder.

**Why a wider radius alone struggles.** At +60, mean projected coverage on missed benchmark Heavy+ forecasts was .162, close to .169 on lighter wet misses. It reached .586 on heavy hits, .382 on false alarms and .070 on correctly silent dry windows. Cutoff fit values were .169, .149, .234, .565 and .028 respectively. Even dry false alarms can have stronger precursors than heavy misses. The mask and rank trackers put the source pixels closer together on heavy misses than hits for both roles. The spread in coverage across ten paths was smaller for misses on benchmark rows and larger on cutoff fit rows. High uncertainty alone is a weak trigger. One moving cell can leave the pixel clear while a successor develops. Distinguishing such cases needs more evidence than the two released probabilities.

### Availability and presentation

* Every matched input uses the nominal age of ten minutes. Benchmark has no confirmed quartet receipt times. The cutoff fit has all 656 confirmed. Newest scan arrival took 326–569 seconds after scan time with median 447. No Cutoff fit −5 scan was available by issue. The fixed scan age cannot explain within-panel variation. On common radar support the hypothetical −5 input modestly reduced hour echo MSE. This is an unavailable-input diagnostic, separate from gauge skill.
* All 56 misses used an active station path. All 656 historical Cutoff fit packets passed issue-time checks. Collector evidence for a recent gauge receipt within 120 minutes was present on 646 Cutoff fit issues, median latest age 30 minutes. This describes the collector, not the exact direct download used by each job. Benchmark lacks that history. No missing auxiliary field uniquely identifies misses. Radar and gauge measure different supports. The replay checks the centered gauge timestamps and the registered Coast pixel. It cannot rule out local radar or gauge error.
* The historical replay simulates grid, station and unified publication at +10, +20 and +30 seconds. Actual older champion receipts overlap 78 Cutoff fit issues, 72 station matched. None of the 56 replay misses has an archived unified publication. No quarter-weight browser outcome can be assigned retrospectively to them.
* The read-only production sample covers 51 nominal five-minute slots from the staged release at 06:40 through 10:50 UTC. Of 49 archived champion snapshots, 44 matched Coast. Excluding the staged one gives 48 snapshots, 43 matched, two absent slots, local lag 61–270 seconds, median 122 and 90th percentile 242. The scheduled 182-second example was above this median. Lag includes waiting and building. The archive cannot separate CPU time, edge propagation and actual screen refresh. A 122-second local lag puts the latest scan about 12 minutes old before delivery. Interpolation in the [browser clock check](ARCHITECTURE.md#the-browser-can-show-probabilities-without-signals) suppresses decision labels independently of the model. No user exposure rate follows from these data.
* The deliberately selected 21 cross-device cases show five flips. The only anchor flip, +30, verified Light. One +55 flip verified Heavy. None accounts for these 56 anchor misses. Reprojecting station values locally changed zero of 3,651 future calls. Four Benchmark misses lie within the largest absolute wet discrepancy observed anywhere in that selected stress sample, about 1.98 points. None on cutoff fit rows do. This maximum is neither an error bound nor a frequency estimate. Full device projection parity remains separate.

## Decision changes only

Keep the released probabilities fixed. Scores cannot change. A threshold separately fitted on benchmark rows provides a chronological transfer check on the cutoff fit rows. The released cutoffs on those rows are in-sample references. F2 weights recall more heavily across **all** wet outcomes. Neither F1 nor F2 distinguishes a light shower from a violent burst.

| +60 rule | Benchmark heavy misses / FP | Benchmark F1 | Cutoff fit heavy misses / FP | Cutoff fit F1 | Cutoff fit burst misses |
|---|---:|---:|---:|---:|---:|
| Released 39.05% | 25 / 38 | .488 | 5 / 43 | .508 | 2 |
| 50% | 29 / 16 | .410 | 8 / 25 | .463 | 5 |
| Minus 5 points | 21 / 55 | .534 | 5 / 54 | .478 | 2 |
| Minus 10 points | 14 / 80 | .561 | 4 / 67 | .467 | 2 |
| 25% | 11 / 95 | .594 | 4 / 73 | .468 | 1 |
| Benchmark F1, 18.70% | Fit | — | 2 / 85 | .471 | 0 |
| Benchmark F2, 12.88% | Fit | — | 2 / 112 | .424 | 0 |

At +60 a five-point reduction costs 17 extra false alarms for four Benchmark windows and two newly covered hour episodes. On cutoff fit rows it costs 11 with no heavy recovery. Ten points recovers 11 and one for 42 and 24 extra false alarms. The earlier F1 cutoff buys three Cutoff fit windows and two new hour episodes for 42 extra dry calls, **14 per recovered window or 21 per episode**. The earlier F2 cutoff adds another 27 false alarms without another heavy recovery. A lower cutoff does not necessarily provide the first useful warning for an event.

Across all future leads a five-point decrease recovers eight and zero with 19 and 16 extra false alarms. A uniform half recovers three Benchmark hits, loses five and removes 31 false alarms. It loses three Cutoff fit hits with 17 fewer false alarms. The earlier per-lead F1 thresholds recover four Cutoff fit misses for 67 extra false alarms. A hindsight sweep permitting no additional false alarms at each lead could recover at most 3/1/0 Benchmark and 0/0/0 Cutoff fit. Thus with the same per-lead budgets, 42/46 and 10/10 misses need a changed ordering or additional information for recovery by a threshold rule. Relaxing the budgets changes that answer. A strictly increasing recalibration can move an operating point but cannot change the ordering.

## Controlled forecast experiments

[Protocol](PLAN.md) records the controls, expected effects and the follow-up motivated by the +55 result. [Tables](TABLES.md) contain every contrast, confidence interval, omission range, earlier threshold and diagnostic oracle. No alternate observation entered a comparison. The native Benchmark scorer checked 41 submissions including the incumbent control. Nine additional fits use Benchmark as training and appear only on cutoff fit rows.

For isolated changes, recover each conditional distribution from its positive wet masses, then set the five probabilities to 1−p and p times each conditional share. The archive contained no zero wet probabilities. An undefined conditional requires original shares and stops the reconstruction. For new zero probabilities retain the known shares internally. When both endpoints are dry, apply the reader's time-weighted conditional rule. All arms leave Now intact. Each intermediate lead recomputes half linear wet plus half original motion, with shares from interpolated wet masses. Checks use the actual production timeline and mobile rendering functions for the affected cell. This is an offline serving calculation. No candidate was installed or timed on the Jetson.

In an upstream fusion change the station and regional mass mix also changes +60 intensity. Suffix `_native` recomputes that mixture before rate translation. +15 and +30 retain quarter shares. For neighborhood probability changes the regional intensity stays at the center. For post-fusion changes such as `motion_all`, the isolated and intended end-to-end anchor calculations coincide. The nine other leads can change even if their raw motion network stays fixed.

| Arm | Benchmark RPS | Cutoff fit RPS | Benchmark gained / lost / ΔFP | Cutoff fit gained / lost / ΔFP |
|---|---:|---:|---:|---:|
| Release | .06421029 | .02242272 | 0 / 0 / 0 | 0 / 0 / 0 |
| Maximum of two experts | .06423292 | .02366980 | 6 / 0 / +40 | 1 / 0 / +24 |
| Equal weights, hour alone | .06419061 | .02226510 | 3 / 0 / −9 | 1 / 1 / 0 |
| Equal hour, native shares | .06419301 | .02216355 | 3 / 0 / −9 | 1 / 1 / 0 |
| Equal weights, all futures | .06406075 | .02216821 | 4 / 2 / −17 | 1 / 1 / −2 |
| Maximum regional p within 3 km, native | .06385873 | .02275275 | 3 / 0 / +15 | 0 / 0 / +8 |
| 25% raw +55 motion at hour | .06389877 | .02222309 | 1 / 0 / −12 | 0 / 1 / −7 |
| 25% raw +60 motion at hour | .06405906 | .02220098 | 0 / 0 / −12 | 0 / 1 / −7 |
| 25% exact motion at all future anchors | .06388986 | .02188634 | 0 / 0 / −17 | 0 / 1 / −11 |

Gains and losses count Heavy+ signals against the released calls. ΔFP is the net change at fixed cutoffs. Higher recall can coincide with worse RPS. Conversely RPS can improve even if occurrence recall declines.

### What each ablation establishes

1. **Controls and fusion.** Carrying the Now probability forward (`persist`) and using per-lead historical design-weighted prevalence (`climate`) lose for both roles. The station and actual regional inputs alone lose Benchmark. A common one-third regional share improves both RPS values slightly but recovers only one Benchmark window and loses one Cutoff fit. Switching only +30 to the current conditional grid (`grid30`) loses both. Reverting +60 to Phase 64 (`old_hour`) gains a little RPS but worsens wet Brier and rescues no heavy case. Removing the station motion adjustment at all leads (`no_motion`) rescues three Benchmark +15 cases but worsens both RPS values. Do not discard it wholesale.
2. **Equal hour.** The weight change alone recovers three of the four feasible Benchmark radar-only crossings, and one on cutoff fit rows. It trades away a Cutoff fit hit exactly on the released boundary. Its net additional detected hour episodes are one and one. Across all future anchors, those episodes already received a signal. The native Benchmark improvement is .00001728 with a paired interval from −.00042289 to +.00017359. The overall rain Brier on benchmark rows worsens. This is a useful fusion control, weak evidence for changing the weight.
3. **Spatial pooling.** Use the ordinary regional hour field in a five-pixel disk. Its mean recovers none, losing two Cutoff fit. The maximum with recomputed native shares has the lowest official Benchmark RPS of the tested arms. Its paired change is −.00035156 [−.00050869, +.00020630]. On cutoff fit rows the change is +.00033003 and every group omission leaves the sign unfavorable. At fixed original false-alarm budgets the maximum yields no net Heavy+ gain at +60 for either role. It raises probabilities where neighborhoods are active, including dry breaks. It qualifies for review by the sole Benchmark rule. There is no automatic release decision in this study.
4. **Sampling and spatial information.** Fit shared L2 logistic slopes with lead indicators on the original pre-2026 Phase 65 training mask, using 5,460 / 5,456 / 5,456 eligible leads. Use weighted standardization, clip at six standard deviations and fix C=.05. Add local and motion areas to point features, then two four-feature tracks. Benchmark future Brier falls .14005 → .13270 → .13128. Cutoff fit moves .04706 → .04891 → .04878. Fitting separate lead slopes helps Benchmark slightly. Removing design weights 1/30 in favor of unit weights improves Benchmark over weighted tracks but worsens Cutoff fit and increases false alarms. Mixing each at 25% with the release (`pull_*`) yields no consistent improvement over the release. The weighted training population differs from matched Coast.
5. **Recalibration and growth.** Fit all Benchmark future wet labels at unit weight using standardized logistic predictors, C=.1, then evaluate Cutoff fit only. A shared logit adjustment fits intercept +.224 and slope .997. It recovers zero and adds 16 false alarms. A smooth lead term, separate lead adjustments or the regional-minus-station difference each recovers one at a cost of 24, 17 or 21 net extra false alarms. Adding mask coverage, then substituting five perturbed paths or ten mask/rank paths recovers none. Adding spread or growth separately recovers one with 19 or 15 additional false alarms. Every one of these nine arms worsens Cutoff fit RPS and future Brier. Smoother radar echo probabilities need not improve surface rain. These results reject this transfer recipe, not the entire class of motion models.
6. **Shared motion.** `motion55` uses the issue's raw network output at +55, before any interpolation. `smooth55` uses the final +55 probability with the same quarter weight. Both improve both roles' RPS but lose a Cutoff fit hit. [Extending the same network](EXTEND.md) to exact +60 preserves much of the gain. `flow_hour` instead replaces the neural regional input at its existing weight. It loses one and two hits. `regional_pull` uses 25% regional after fusion and recovers three Benchmark but loses one Cutoff fit. `shrink` uses 25% training climatology and no new information. It improves Cutoff fit RPS to .02172750 while losing all three Cutoff fit hour hits, and worsens Benchmark to .06503846. A change in mean level alone can look effective on a dry sample.
7. **Shared motion across all three anchors.** `motion_all` combines 75% released p and 25% raw Phase 72 p at each requested lead, without refitting. Future-only RPS falls .06672769 → .06630045 and .02415809 → .02344291. Future Brier falls .118457 → .117128 and .046364 → .044786. At the hour, average precision rises .603 → .637 and .405 → .426. Yet wet-only hour Brier rises .428 → .444 and .349 → .356. Dry-only error falls .0478 → .0395 and .0313 → .0286. The nine intermediate leads worsen on benchmark rows (.065831 → .066081) and improve slightly on cutoff fit rows (.022439 → .022398). The +15 burst RPS gets worse on both. Cutoff fit loses ten wet hits including one Heavy+ while removing eleven net false alarms. Earlier per-lead F1 fitting gives six Cutoff fit heavy misses for both release and this challenger, with 153 false alarms each. The additional ranking information is real in these samples. Its value for heavy rain warnings remains unproven.

### Uncertainty and additional history

The [paired tables](TABLES.md) use candidate minus release, sampling whole original groups with replacement 10,000 times and dropping each group in turn. Each draw pools issues within sampled groups. The eight and nine blocks include three and six quiet dates. Only three and two contain Heavy+. These are proxies for independence. A long storm can dominate. The `motion_all` RPS differences are −.00032043 [−.00043563, −.00007800] and −.00053638 [−.00091247, −.00006610]. All single-group omissions preserve the RPS sign. The Benchmark hour Brier interval includes zero. These intervals condition on fixed fits and the search already made. They omit tuning uncertainty and repeated inspection. Even robust-looking RPS gains do not establish a transferable event recovery rate.

The original +30 and +60 blend weights already used Benchmark. The released future cutoffs already used Cutoff fit. Both informed prior selection. Fixed arms have no new evaluation-trained parameters. The calibration and threshold transfer fits use earlier observations only with disjoint verification windows. They are chronological tests of the added stage, not clean tests of the complete architecture. All new comparisons are retrospective. No neural architecture was trained on the small matched storm sample.

The [consolidated archive](../coast-history/README.md) adds 8,645 keys, 8,598 complete. It includes 814 original matched keys already present in regional history. Eligibility labels cannot be treated as independent draws. After the final matched issue, requiring a gap exceeding the last +62 verification minute plus 25 minutes of radar history, all targets and all radar receipts by issue leaves **1,501 issues**, 35 Heavy+ pairs, 21 distinct heavy targets and two additional storm groups. Neither additional wet storm overlaps the matched storms. One quiet date also occurs in the matched data. Station and auxiliary eligibility still need separate checks. Those issues remain unassigned. No model here fitted or scored them.

## Prioritized research decisions

1. **Separate the visibility problem.** Prototype a timestamped indication of the next positive published target while preserving interpolated probabilities, clock error handling, stale suppression and expiry. Replay missing slots and log issue, scan receipt, grid ready, station ready, local publication, upload acknowledgment, edge visibility and render time independently. The current data support a display review, with no change to decisions.
2. **Prioritize the +60 dry-start problem.** Retain equal-hour and shared motion as simple controls. Train one shared occurrence model including the three actual anchor leads and assess lead interactions before separate networks. Compare identical scans with longer causal history, local spatial patches and evolving multi-cell motion. Test whether persistent upstream echo, new growth and decaying echoes separate at equal false-alarm budgets. Use only confirmed issue-time inputs. Include a no-extra-history control. The key test is whether the model separates new arrivals from cases that stay dry when both initially have low to moderate probabilities.
3. **Review the split before using additional observations.** Deduplicate issue keys, block shared storms and scans, purge overlapping verification and input histories, account for delayed gauge and auxiliary lookbacks, and freeze selection, calibration and test roles separately. Report grid-only fallback, missing issues and receipt-confirmed eligibility. Keep v3-peak3 unchanged. The two additional storms can stress-test transfer if approved. They cannot settle rare-event skill.
4. **Keep policy separate.** Retain inclusive direct decisions. If the intended warning product values earlier detection, specify acceptable extra dry alerts per newly warned episode and required lead before fitting. Compare that policy against F1 on the same forecast. A monotone shift cannot create discrimination. Avoid a blanket lower cutoff, maximum-of-experts alert or blind neighborhood search.
5. **Keep conditional intensity and device parity open.** Test the +15 burst regression with p fixed. Audit decoded-input equality and cross-device projections on representative schedules including off-boundary cases. No evidence warrants changing target semantics or introducing a numerical tolerance.

A production proposal would need the existing approval, signed review and release process. Keep one immutable issue and one forecast. Reuse decoded scans and existing cache limits, key any new projection cache by ordered scan digests and fit version, bound computation at grid scale, and retain current retry, deadline and expiry behavior on failures. No extra provider traffic is necessary for the shared motion control. Its actual embedded runtime still needs measurement.
