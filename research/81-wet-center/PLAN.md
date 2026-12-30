# Wet-center spatial protocol

This is a retrospective factorial follow-up to Phase 80. Some configurations and the matched observations have already been examined. The two missing combinations of training eligibility and target have no role in defining this protocol.

## Primary experiment

Cross all 2 × 2 × 5 choices. Hold the four scans, 47 spatial and motion features, design weights, fit implementation, regularization, issue schedule, Now, occurrence and baseline translation fixed. Change only future conditional intensity. Fit from the historical train mask. Keep development and all matched rows outside all fits.

- Eligibility is any positive minute in the complete window or positive center minute. Apply it to training alone.
- Fit either the five-minute mean rate or the strongest three-minute mean. Apply Phase 80's training-only mean-to-peak table to both mean models. Freeze this table across eligibility settings so a calibration change cannot masquerade as an eligibility effect. Direct peak predicts the verification classes.
- Use monotone schedule weights on the new forecast at +15, +30 and +60. Short uses 1/0/0, through uses 1/1/0, full uses 1/1/1, taper uses 1/.5/.25, and half uses .5/.25/.125. The last isolates a uniform reduction including +15. The rest of the weight goes to translated v7.

Expect center eligibility to increase heavy probabilities at some cost on dry windows. Expect full influence at +60 to be fragile. Test mean against peak in both populations. Compare matched changes at each setting, simple effects averaged equally over the other factors, and the interaction of eligibility and target. Attribute the gap between the earlier finalists by averaging each factor's contribution over all six switch orders.

## Controls and sensitivity

Recreate v7, v7 with projected rank at +15, midpoint, #68, #70 and center peak through +30. Check both analyses against Phase 80 and v7 against the exact registered snapshot. The latter two finalists are also factorial cells.

1. Refit the mean conversion on center-eligible rows. Vary the classifier population and the conversion population independently.
2. Give off-center rows 25%, 50% or 75% weight instead of discarding them. Keep the full-window mean conversion fixed. Test across targets and schedules.
3. For each target, train on 50 random all-wet subsets matched to the center sample counts at each lead. Compare distributions of scores with the restricted fit. This probes sample size sensitivity, not sampling uncertainty. Never select a seed.
4. Retain the all-window scaler and total loss weight in a center-only refit. Separately shift all-window class priors to center priors using weighted training frequencies. Compare with actual center training for the through and taper schedules. Treat prior shift as an intervention, not an assumption about future weather.

## Evaluation

Use the locked v3-peak3 score and decision pipeline on 561 issues. Rank only by unrounded benchmark normalized RPS including Now. Use the 656 cutoff rows for diagnostics only. Report both core and sensitivity results. No automatic selection of a new policy or activation. Include boundary Brier, wet-only Heavy+ calibration and discrimination, actual wet, dry and Heavy+, bursts, nearby dry-bracketed bursts, lead splits, signal splits, intermediate forecasts and current rain decisions. Retain reliability and operational counts. Compare losses paired by issue and omit whole groups. Use 10,000 grouped bootstrap draws and simultaneous sensitivity across the scheduled candidates. Report distinct targets, group counts and sensitivity to dominant storms. Prior inspection rules out independent confirmation. The subset metrics cannot rank calibrated probabilities on their own.
