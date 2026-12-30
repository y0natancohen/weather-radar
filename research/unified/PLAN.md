# One forecast at the Coast gauge

**Scope.** Use the deployed December 17 forecasts as controls. Score +15, +30 and +60 at the same Coast pixel. Now stays unchanged. This test cannot establish how far inland a station correction transfers. Keep all predictions and cutoffs offline.

1. Verify the registered `v2-centered` manifest, evaluation rows and snapshots. Check the compressed Coast replay and the uncompressed submission against the decision report. Reconstruct regional probabilities from the recorded projected coverage and serving parameters. Rebuild the five-class Phase 43 control from the same snapshots. Check complete centered five-minute totals against all 1,683 benchmark labels. Fail on mismatched keys, hashes or incomplete truth.
2. Verify both December replay digests and decision reports. Match issues, leads and raw gauge readings. Skip missing five-minute windows for all methods together. Keep every weather regime, including issues where Coast's motion input was unavailable. Preserve the December 15 06:00 UTC split and its six-hour dry break. Fit F1 thresholds on the matching earlier predictions whose last label ends before that break. No release threshold or later outcome enters those fits.
3. Compare regional with Coast wet probability plus regional conditional intensities. Blend 5%, 10%, 25% and 50% regional probability into Coast. Test an upward radar odds correction (×4), a 25% blend after that correction, a 10% blend only when corrected radar exceeds Coast, and a 25% blend only when it falls below Coast. Test a 50% blend in log odds. Retain the grid's conditional intensity shares in each case. These are fixed hypotheses about radar underprediction, false alarms and complementary signals. Do not tune on the holdout.
4. Rank by equal-lead Brier. Report normalized five-class ranked probability score (RPS), cumulative errors, calibration in the mean and lead-level results. For receipt replay report precision, recall, F1, misses and false alarms at earlier fitted cutoffs. Separate release threshold diagnostics. Use paired resampling of whole UTC dates. Report storm and transition diagnostics with their coverage.
5. Check strict improvement against **both** references at every future lead on the matched probabilities and holdout decisions. Equality, missing evidence or a regression fails this additional user goal. This does not change repository promotion policy. A candidate still requires a matching submission, decision pipeline, performance and coverage checks at other stations, independent review and explicit approval.

Run from repository root with `DATA` set to the verified `v2-centered` directory.

```sh
uv run --locked python -m unittest discover -s research/unified
uv run --locked python research/unified/experiment.py "$DATA" > /tmp/unified-scores.json
cmp /tmp/unified-scores.json research/unified/results.json
```

The public archive tests run without local snapshots. The full comparison needs the historical v2 source export. No credentials, phone coordinates or network access are required.

## Follow-up after inspecting the first nine alternatives

The initial 25% blend cut dry error but hurt every wet storm. Test bounded adjustments using both component forecasts available at the same issue. Weight a corrected radar decline more heavily at low Coast probabilities, then try the converse. Compare a smooth gate using the regional signal relative to its typical dry floor (a fixed 1% scale) and a 10% blend of Coast with a steeper radar odds correction (×10). For a final control sharpen the Coast odds by raising them to 1.2. These five additional tests reuse inspected data and carry selection bias. No candidate can count as beating current alerts unless it also beats both release controls in the holdout diagnostic.

## Additional checks and next experiments

Run the [Now controls](NOW.md) and [spatial transfer replay](SPATIAL.md) separately. The registered comparisons above cannot measure citywide performance. To test one predictor that uses station information at every location, use the following order.

1. Inventory minute-level station readings by site, storm and dry day. Reject missing windows with the shared target functions. For each target site, remove the site's readings and all derived peer features from model inputs. Keep a separate all-input run with the same labels. Preserve the target location's own projected radar.
2. Train on earlier storms only. Compare a local five-minute radar refit with displacement along radar motion, a distance-weighted station residual and a learned blend of local radar, station age, wind, GFS and METAR. Fit the blend on out-of-fold expert predictions. Reproduce the unmodified controls before adding any inputs. Include no-gauge and delayed-gauge controls.
3. Predict the four wet intensities conditional on rain. Compare site-independent fractions with a smoothed five-class local fit. Keep probabilities normalized for both missing and complete expert sets. Fit release thresholds only after selecting probabilities.
4. Repeat the paired lead, onset, storm, dry-day and uncertainty checks with issue-time receipt constraints. Report location and publication coverage, rate of fallback, deadline misses and latency alongside skill. Test a unified release only through ChampionPredictor. Keep any method that lacks evidence for a required metric out of the all-metrics winner list.
