# One-hour motion and gauge verification

## Locked decision rule

Test whether slowing or mixing the radar motion can improve both the nine-location central Tel Aviv echo CSI and the Coast five-class peak-rain RPS at +60 minutes. Repeat the quarter-hour sampling and same target clocks from phase 44. Four scans end ten minutes before issue; verification is 70 minutes from the final scan. Use the phase 43 frozen rain model with its usual delayed Coast gauge history. Score every candidate on the same reference-defined active cases. Test unchanged and frozen phase 44 intensity-only logit offsets. Gauge outcomes come exclusively from complete ten-minute gauge windows. Future radar is opened only for echo verification.

Test stationary, 25%, 50%, 75% and 100% travel along the frozen optical-flow path. Add an equal mixture of the half, three-quarter and full fields and a local adaptive blend of half and full travel. The latter downweights full motion where recent forecast error is large. Use smoothing of two radar pixels, with one and four as sensitivity variants at half and full speed. Try echo thresholds 0.30 and 0.50. Retain all thresholds in the leaderboard; they affect CSI only. Also score a raw last-mask repeat and the original phase 44 full-motion echo forecast.

Lock on February 2026: the selected candidate must improve active Coast RPS against the phase 43 frozen distribution and strictly exceed the higher of raw-repeat and original full-motion spatial CSI. Of those qualifying, minimize gauge RPS, then maximize spatial CSI. Ties use enumeration order. If no candidate qualifies, retain the incumbent. Apply that lock unchanged to Nov 23–Dec 6. Compare paired changes with 5,000 two-day block resamples and report intervals and coverage. Published calendars were reviewed previously; this evaluation is retrospective. No prospective qualification or deployment is implied.

## Results

February selected **full motion, four-pixel Gaussian coverage smoothing, radar threshold 0.30, and the fixed +60 radar-strength offset**. The original full-motion reference uses two pixels, threshold 0.50, and the unchanged phase 43 rain distribution. The selected candidate failed the joint confirmation rule.

| Calendar | Matched radar location-times | Echo prevalence | Raw repeat CSI | Original full-motion CSI | Locked CSI | Coast active cases / wet | Original five-class RPS | Locked RPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| February selection | 18,279 | 1.33% | .0843 | .2694 | .2790 | 358 / 28 | .016973 | .016962 |
| Later confirmation | 10,377 | 9.15% | .1964 | .1765 | .2203 | 541 / 135 | .084372 | .084471 |

On confirmation, lowering the echo threshold and widening the coverage blur increased detection from 228 to 324 hits and reduced missed echoes from 722 to 626, at a cost of 179 extra false alarms. The selected CSI difference versus the original full-motion forecast was +.0438 (two-day paired 95% bootstrap interval +.0205 to +.0646). Its difference versus raw repetition was +.0238 (−.0160 to +.0950). The nine points share storms. The selected gauge RPS rose by .000099 (+.000046 to +.000139), a 0.12% loss against the frozen gauge forecast.

| +60 motion field, default blur 2 / threshold .50 / no strength | February CSI | Later CSI | February gauge RPS | Later gauge RPS |
|---|---:|---:|---:|---:|
| Stationary, smoothed | .0903 | .2060 | .025596 | .084163 |
| Quarter distance | .0757 | .1954 | .024034 | .083274 |
| Half distance | .1340 | .1728 | .020972 | .084411 |
| Three-quarter distance | .1881 | .1729 | .019256 | .086021 |
| Full distance | .2694 | .1765 | .016973 | .084372 |
| Equal three-speed blend | .2086 | .1557 | .017762 | .083046 |
| Adaptive half/full blend | .2620 | .1794 | .016820 | .083298 |

The equal blend at threshold .30 and without a strength offset scored .2192 CSI and .083046 RPS on the later calendar. It failed February's decision rule. That row provides an exploratory prospective comparator. Selection confidence is limited by just 28 wet Coast cases and prior inspection of these calendar periods. Never select or retune a deployment using these confirmation results.

## Reproduction and inference

Run `uv run --locked python research/45-forward60/motion.py` with the project's local radar and gauge archives. Only optical flow, four input frames, and the already frozen probability maps are needed at issue time; the study uses observed future frames and gauge peak labels separately during evaluation. Echo CSI uses all matched location-times and gauge RPS uses complete active Coast cases. The results file records all 44 configurations, dates, counts and uncertainties. Full-speed outputs reproduce the established phase 44 CSI counts exactly and gauge RPS to numerical tolerance.

`project60(frames, mode, blur)` returns three arrays in the same spatial coordinates as the phase 44 flow pipeline: corrected radar growth, smoothed echo coverage and the projected intensity rank. For the locked candidate use `("full", 4)` and threshold the coverage at .30. For Coast gauge probabilities pass site growth, coverage, the maximum growth within a centered 5 × 5 pixel area, and the existing delayed gauge history to the phase 43 frozen blend. Add the already fitted phase 44 +60 rank-times-strength coefficients to its log probabilities, then normalize with softmax. Retain the original forecast without this adjustment for the paired comparison.

## Second round, registered after reviewing the first round

This is an exploratory redesign on reused calendars. Give the radar and gauge outputs separate heads. For each spatial location, take the fraction of stationary-to-full travel paths at quarter, half, three-quarter and full distance whose two-pixel blurred coverage exceeds 0.30. Add the unshifted last observed echo with weight 0, 0.10, or 0.25. Test fractional thresholds 0.40, 0.50, and 0.60. This uses only observations available by issue.

For gauge probabilities, retain 75%, 90%, or 50% of the phase 43 reference distribution and mix the remainder from either the three-speed blend, the adaptive half/full estimate, or the stationary field. The mixture is applied after the frozen gauge model, with no additional intensity offset. Predeclare a further conservative alternative for the three-speed mixture: switch on the 25% update only when the range of four speed coverages at Coast is at least 0.20. This round neither fits parameters nor changes gauge labels.

In February remove one contiguous seven-day period at a time, yielding four leave-week-out views. Require each spatial candidate to exceed both full advection and raw repetition by at least .005 CSI in every view and over the whole month. Require each gauge candidate to improve RPS by at least .00010 in every view and over the whole month. Choose the eligible spatial head with highest full-selection CSI and the eligible gauge head with lowest full-selection RPS. A new joint candidate requires both to pass. When one head fails, freeze any passing head plus the unmodified reference for the other, and report the best point-score alternative as diagnostic only. Compute confirmation once, with paired two-day resampling; a reused calendar cannot qualify a model for promotion. Stop the historical loop if no robust dual configuration survives.

**No new two-head candidate passed the second-round screen.** The best February spatial candidate used at least two of four speed fields above .30 coverage (no raw-echo weight): CSI .2036 versus .2694 for original full motion. It lost to the reference in three of the four leave-week-out views. The largest February gauge point gain used a 50/50 probability blend of adaptive half/full motion and frozen full motion (.016833 versus .016973). Removing the first week made that gain reverse by .000114. No gauge candidate achieved the minimum .00010 advantage in every omission. The robust lock therefore retained both reference heads. This was a stability check on fixed rules, not a refit within each fold.

The rejected point-score pair provides a useful failure diagnosis. On later dates its echo CSI was .2486 versus .1964 for repetition and .1765 for full motion. Compared with full motion, hits rose from 228 to 438, misses fell from 722 to 512, and false alarms rose from 342 to 812. The paired CSI gain against repetition was +.0522 (95% interval +.0123 to +.0777). Its RPS was .083724 versus .084372 for the frozen distribution (difference −.000648, interval −.001359 to −.000021). The same spatial rule was substantially inferior in February, when echoes were rarer. The later success cannot retroactively clear the February stability test; prospective comparison is needed. The historical search stops here.

Run `uv run --locked python research/45-forward60/round2.py` to reproduce. To reuse derived radar calculations between the two studies, run `motion.py --cache`, then `motion.py --score-cache` and `round2.py --score-cache` with the same interpreter. Temporary cache files contain public derived inputs and matched verifying echoes for research only. The normal invocations rebuild from raw scans.
