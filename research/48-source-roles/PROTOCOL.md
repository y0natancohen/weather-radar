# Source roles for local rain forecasts

The ten experiments use the previously inspected phase 47 calendars. They estimate retrospective performance. Rank models by the direction and size of matched Brier differences. The region's five long-history gauges supply the main panel. Record training predictors, training targets, inference predictors and independent verifying observations for every comparison.

Use the phase 47 target and reporting delays. For the main experiments, predict whether the ten minutes ending five minutes after nominal target time contained measurable rain. Forecast leads are 15, 30 and 60 minutes. Keep gauges' native intervals and require complete observations. Compare models on the exact same verification rows. The primary diagnostic uses valid, issue-time active radar. Also score the entire verified schedule, including quiet periods and missing radar. Each site–lead cell has equal weight. Brier loss is the squared probability error; lower is better. Report sample counts alongside scores.

Fit the main supervised models on 2025. Use the frozen March 7–31 and November 23–December 6, 2026 calendars for temporal comparisons. No tuning on either panel. For strict geographic rotation, exclude the whole target station's observed features, labels and contribution to regional aggregates throughout fitting. Its geography and remotely sensed radar or satellite pixels remain eligible. For a temporary outage, keep the station's past training labels and mask its observations at issue time. Full inference exposes every eligible source family for the particular model.

1. Radar predictors, gauge labels. Estimate pooled temporal performance with held-out future observations.
2. Add past local and neighboring gauge inputs. Compare with a same-fit-procedure radar baseline, and mask the local station at inference.
3. Rotate the verifying gauge out of training inputs and labels. Compare all-source against fold-matched radar, and against known-site and temporarily hidden forecasts on the identical test rows.
4. Fit on Coast labels only and predict at Kfar, then reverse. Use position-relative radar features. Compare transfer against a model fitted locally with the same representation.
5. Fit with neighboring-gauge history. With a previously unseen target, toggle a single donor at inference, keeping parameters and all radar features fixed.
6. Cross random gauge masking at training with all-available and local-hidden inference, at both known and permanently held-out sites.
7. Distill a rich-input teacher into a radar-and-gauge student. Generate temporally out-of-fold teacher predictions and compare students trained on identical labeled rows.
8. Train using future radar as an auxiliary target alongside gauge rain. Compare equally supported gauge-only training and score against future gauge outcomes with identical issue-time inputs.
9. Use municipal gauges exclusively for evaluation, then expose municipal peers at inference while keeping each verifier hidden. Keep all municipal observations out of fitting. Use the short December 7–9 panel independently.
10. Cross personal-station historical labels with personal-station readings as inputs. Evaluate all four arms on identical future official-gauge observations at compatible 15-minute resolution. A separate chronological pilot is appropriate where personal-station data do not span the main training calendar. Record actual temporal/spatial support and limits on attribution.

Keep predictions, acquired local data and large fits under the ignored cache. Store repeatable scripts, counts and aggregate results in this directory. The experiment does not alter serving or scheduled collection.
