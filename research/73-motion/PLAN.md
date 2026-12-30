# Phase 73 · Motion and rain between published times

**Decision to inform.** Can one spatial forecast and a simple combination rule improve on the Phase 72 equal blend enough to justify extra work on the server? Preserve the existing predictions at issue, +15, +30 and +60. Test +5, +10, +20, +25, +35, +40, +45, +50 and +55 minutes. Do not change serving, thresholds, the UI or the tracker registry.

This plan precedes the new rain scores. All Phase 72 storms have already been examined. Treat the new comparisons as retrospective. The spatial and rain outcomes answer different questions.

## 1. Reconstruct inputs once per issue

- Baseline revision 56a294d, [v6](../../serving/champion.json), [Phase 72](../72-five-minute/README.md). Verify the model, source hashes, issue order and centered gauge labels. Keep four scans ending ten minutes before issue. Historical scans assume that schedule. The 801 receipt cases require logged arrivals by issue. Ignore all later scans during inference. Never mix issues or replace missing readings with zeros.
- The [registered tracker](../62-radar-tracking/tracker_champion.json) is combined. It transports echoes with mask Lucas–Kanade, smooths coverage and applies a decaying growth correction. The strongest March reference was rank flow. The Phase 63 dual network led on the earlier December receipts. Include exact combined in every main candidate and compare the others as additions. Keep unmodified controls to measure its marginal value.
- Compute fields at 13 times from one set of velocities. Split costly extraction from model fitting. Validate reconstructed features against the archived anchor fields and recheck the Phase 72 scores. Keep hashes, predictions and restartable outputs locally. No new provider traffic or device changes.

## 2. Test spatial predictions

Compare the registered combined projection, rank and mask flow, a stationary crossfade of combined fields, and two-way interpolation. For the latter, move the earlier predicted field forward and the later predicted field backward to the requested time, then average by temporal distance. Both fields are generated at issue time. Compare using mask or rank velocity.

Use the same 15-channel dual-flow radar features at the actual target rather than blending final rain probabilities. Extend the frozen three-lead network by interpolating lead indicators, clamping to its earliest code for short leads. Refit a second radar-only version with explicit five-minute leads. Train it on the 2025 development archive only (20-minute origin sampling, 96 pixels per origin per lead, 24 and 12 hidden units, 16 Adam epochs). The latest training verification is March 31, 2025. Do not tune on later radar.

On the December receipt schedule, compare radar forecasts against verifying scans using common target support. Use Phase 62 pooled 9×9 fractions skill score (FSS), original geographic weights, central critical success and echo extent. Report counts by lead and separate the three anchor checks. Use 0.5 for transported coverage and the existing 0.34 neural cutoff as a diagnostic. Score continuous echo error separately where possible. No new tracker can qualify for registry promotion here.

## 3. Test surface rain on the identical issue schedule

Use the [regional panel](../72-five-minute/REGIONAL.md), original weights and research/rain_target.py. Each target requires five observed gauge minutes from −2 through +2. Train the neural rain mapping on 4,504 pre-2026 issues from April 2, 2025 onward to prevent overlap with learned radar training. Apply this same cutoff to every new rain fit. Earlier models remain unchanged reference arms. Fit calibration and select strategies on 2,721 earlier 2026 issues. Evaluate once on the later 3,470 issues with 31,194 eligible pairs. All members use one shared lead-aware network across nine new times, with the same fixed three seeds, regularization and four transition outcomes as Phase 72. Measured current rain never enters inference.

Use the original Phase 72 spatial context plus exact combined coverage and rank, both at the point and averaged nearby. Cross these three factors for twelve input sets.

| Factor | Levels |
|---|---|
| Exact pure optical-flow projections | Off · rank and mask |
| Spatial interpolation of combined fields | Off · mask-velocity warp |
| Learned echo projection | Off · frozen dual · dense dual |

Add diagnostic fits for stationary crossfade, rank warp, rank alone and mask alone on top of combined. Fit one matched-window Phase 72 rank and mask control without extra combined channels. Compare the original Phase 72 equal blend, unmodified spatial network and pure linear probabilities. The latter require no refit.

## 4. Add probability corrections and combinations

For every new feature set compare the following six rules.

1. Use the spatial rain network directly.
2. Average the network and the linear probability equally.
3. Fit one nonnegative convex network weight by weighted Brier across all leads.
4. Fit a correction on the log odds of the linear estimate, using motion, lead, anchor disagreement and change from the predicted anchor fields.
5. Fit the correction with the spatial rain network as an additional input.
6. Learn a bounded weight between linear and the spatial network from disagreement, lead and motion evidence.

Use fixed regularization. Produce out-of-fold calibration predictions grouped by storm or quiet day with a temporal purge at the edges. Each learned correction trains on calibration rows only. Original v6 Now used the calibration period, so never present those scores as unseen performance. Fit the final rule on all calibration rows. Keep the conditional wet shares of linear interpolation when assigning intensity classes.

## 5. Decide and stress-test

Primary comparison: choose one champion-inclusive strategy across all nine leads by lowest equal-lead mean Brier on calibration predictions, ties favoring fewer inputs, then compare with the frozen Phase 72 equal blend. Also score each approach against linear interpolation. Summarize factor effects on matched arms. Disclose the best later score as exploratory. Never assemble a production policy from test minima.

Use 5,000 paired storm and quiet-day draws with the same issues across all leads. Report 95% intervals, deletion of each wet group, unweighted and confirmed-receipt sensitivity, earlier-cutoff alert F1, precision and recall, five-class ranked probability error, calibration bias and rain transitions. Apply nine-lead Bonferroni intervals to the primary lead comparisons. Join the matched Coast history to the regional issue calendar and substitute same-issue station anchors. Preserve the original calibration and receipt eligibility flags for sensitivity checks. This join reuses observations and cannot establish independent replication.

Use Phase 72's engineering screen relative to the previous equal blend. A more expensive choice needs at least 2% relative reduction, an aggregate interval below zero, improvement on receipts and no reversal on omission of a wet group. This screen guides the design recommendation only. Rank probabilities by Brier. Translate the result into a rolling 15-minute display with no extrapolation beyond the last target. Assess compute and operational requirements separately. No full-grid or one-minute performance claim follows from point tests.

### Calibration details fixed before comparing rain scores

Use five folds of complete issue groups shuffled with seed 73. Remove fitting issues within 87 minutes of any held-out issue to separate input and target windows. For each fold and the full refit, balance leads equally, preserving sampling weights inside each lead. Use ridge penalty ‖β‖² on summed losses with effective total weight equal to the number of issues. The linear-logit offset and joint correction minimize cross entropy. The sigmoid gate minimizes Brier, with shrinkage toward a 50/50 weight. The global mixing rule is the analytic minimum-Brier convex weight. The correction terms include lead, position in the gap, linear probability and its uncertainty, signed and absolute endpoint change, and square-root radar summaries with deviations from interpolated anchor summaries. The joint correction and gate also see the network's disagreement with linear in probability and log-odds units.

For a diagnostic of finite-map edges, repeat the paired scores excluding rows where either warp would sample outside its 82-cell output grid. Keep the primary population intact. Include stationary neural echo crossfades as auxiliary radar controls.
