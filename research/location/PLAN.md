# Location-aware multisource experiments

## Registered inputs and scope

Use the v2-centered split and the shared five complete increments at offsets −2 through +2 minutes. Keep train and evaluation separate. Retain all matching rows, including clear weather. The Coast Motion forecast plus conditional regional intensity, smoothed Phase 59 Now and the requested point's local radar forecast are the references. Include the older Phase 43 five-class control for future horizons at Coast. Carry out sensitivity checks at every other station with eligible labels. Never score another location against Coast as a proxy.

## Training and inference

1. Build radar fields from the four archived images. Reproduce the point forecast and test a local coverage refit, local echo strength and trend, isotropic neighborhoods and motion-aligned neighborhoods. Reserve previously trained Phase 58 and 59 probabilities for evaluation controls. Exclude these fitted columns from earlier training folds.
2. Add local distance-weighted station history, age, wind, upwind gauges, airport observations and onshore/offshore numerical forecasts. Exclude a verifying station before deriving any station summaries. Hold observations 25 minutes longer in a delay stress test. Compare each source group by ablation. Separate unavailable observations from zero rain.
3. Fit regularized logistic experts on earlier training rows. Generate expanding-window predictions with a time gap. Learn convex ensemble weights on out-of-fold training forecasts. Compare regularization and a fixed equal-weight ensemble. Compare local conditional intensity fractions against regional fractions keeping the rain probability fixed. Never use the final evaluation labels to fit weights, calibrators or thresholds.
4. Use individual F1 cutoffs per horizon fitted on chronological out-of-fold forecasts. Keep release controls at their published thresholds. These candidate cutoffs are research diagnostics. Score every case with a complete label. Bootstrap whole UTC dates together. Separate onset from continuation, cessation and dry windows. Group storms with six dry hours or gaps in the minute archive.
5. Verify the fitted candidate as a single predictor over the complete grid. Test missing or delayed sources, old revisions, borders, distinct locations and repeated predictions. Keep fitted artifacts and any candidate threshold policy separate from the active configuration. Do not deploy.

## Decisions

Rank probability forecasts by equal-lead future Brier and report Now separately. Evaluate five-class ranked probability score, reliability, precision, recall, F1, missed windows and false alarms. Ties, missing evidence and losses disqualify a strict across-the-board claim. Forecasts use reconstructed issue-time lags unless a receipt archive establishes availability. Coast-only training does not establish transfer across locations. A station with only wet observations cannot verify false alarms.
