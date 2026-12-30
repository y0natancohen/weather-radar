# Five-minute rain forecast study

Use the v6 release at 56a294d. This is an offline comparison at the public Coast gauge. Do not change any production decisions. The nine new leads are +5, +10, +20, +25, +35, +40, +45, +50 and +55 minutes. Retain the four existing anchors for every method. Use no extrapolation or forecast from another issue.

## Primary experiment

Use Phase 65 regional rows and the historical sampling weights. Require all four v6 anchors and the same centered target per issue and lead for every comparison. Reject missing minutes per research/rain_target.py. Scoring eligibility does not depend on the observed Now state. Fit dedicated models before 2026. Use January–June 2026 local time to fit endpoint combinations, choose the lowest weighted Brier dedicated model per lead, fit a convex mixture of that model with linear interpolation, and set separate inclusive F1 cutoffs with decisions.best_threshold. Evaluate on later historical and confirmed receipt issues. Some earlier studies have inspected these storms. The v6 Now fit includes the calibration period. It does not provide independent predictions for estimating skill there.

Compare linear probability interpolation to nearest endpoint, left endpoint, cosine easing, linear log odds, shape-preserving cubic, optimized two-endpoint weight, and four-anchor logistic regression. Compare dedicated direct, conditional and multiclass regressions, shallow boosted trees, and shared neural models with spatial context and lead-specific motion. Direct inputs exclude the learned tracker channel trained on some early scans. For each new lead compare the validation-selected dedicated model with linear as the primary complexity test. The same choice blended with linear is a secondary test. Also compare one model selected by equal-lead validation Brier across the nine leads. Report test minima as exploratory, never as a fitted policy.

## Evidence and simplicity

Rank rain probabilities by the equal-lead mean of weighted Brier scores. Compare on the same issue pairs. Report unweighted and confirmed-receipt scores, class balance, log loss, calibration bias, validation-threshold precision, recall and F1, onset, persistence and clearing diagnostics. Check the five intensity classes separately with the average squared error across four cumulative probabilities. Do not interpret F1 as the ranking metric.

Use 5,000 paired resamples of issue storm and quiet-day groups, preserving correlations across leads. Report 95% intervals on differences from linear. For the nine primary per-lead comparisons show Bonferroni-adjusted intervals as well. Repeat omitting each wet group. Prefer linear for the interface unless a more complex policy gives a repeatable improvement. As an engineering screen flag gains of at least 2% relative Brier with an interval excluding zero, no sign reversal on wet-group omission, and a gain on confirmed receipts. Report raw effects even if they miss that screen. These thresholds guide design discussion only. Small numbers of storms limit inference. No test-tuned alerts or model changes.

## Station and publication checks

Use the [matched Coast history](COAST.md). Reproduce the original calibration on the v2-centered keys from November 26 to December 6. Check the resulting methods where the December 12–18 log confirms timely inputs. Do not count the same issues again as regional observations. Assess actual archived v6 issues from December 19 onwards separately where available. Distinguish finalized observations from recent provisional readings. Exclude late publications from the affected forecast windows. Check the clock behavior of a 15-minute rolling display at five-minute offsets. This experiment cannot establish skill at intermediate one-minute offsets, beyond the last anchor or at unverified locations.

Before scoring, include one more dedicated regression (motion) using both trajectories at the actual target, and a five-class version (motion_classes). This isolates the effect of projecting to each timestamp from that of changing to a neural model. Use the same fixed regularization and selection procedure. For the blended binary forecast also test retaining the linearly interpolated conditional wet shares. This evaluates a low-cost way to display the full bar.

## Exploratory follow-up after the primary run

The initial aggregate blend met the engineering screen and the single validation choice had the best test mean. Compare that single model with linear at a fixed 50% weight, one shared weight fitted by validation Brier and nine validation-fitted weights. Preserve the intensity mix in each. Recompute the original comparisons and check equality. Include complete-issue and receipt-only sensitivity. These comparisons use the same test period and do not count as independent confirmation.
