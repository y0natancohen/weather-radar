# Phase 62 • Radar motion before rain

Registered against 0d6d2fc7 before field comparisons. Offline only. Dates, support and exclusions are in inventory.json. Use the Phase 32 deduplicated archive and the repository decoder. Ignore all gauges, phone reports and meteorological covariates. No forecast may read beyond four consecutive scans ending at S. Hash the forecasts before reading verifying fields. Score every available S+5 through S+70 map per method. The primary issue +15/30/60 measurements use S+25/40/70. There is no claim of historical receipt availability. Use an additional 24-hour gap split as sensitivity only. Never impute dry values across gaps.

Development uses 2025. January and February 2026 select a fixed flow and treatment per lead. Reserve March through November 25 for one confirmation. Keep whole radar events together across cuts. Nine connected pixels in the inner 130 square start activity, six continuously observed clear hours separate events. Purge crossing events including support. A substantial part of the archive is fragmentary. Strict confirmation has only three active blocks, so all replacements are exploratory. November 26 onward is for transfer. Keep retrospective historical inspection explicit.

## Bounded arms

Run the fixed arms together to reuse decoding and flow. Each control is causal. No gauge fitting or trainable terms in these rounds.

- 0. Last frame, global translation, pure three-mask pySTEPS Lucas–Kanade (LK) and Phase 04 combined growth/blur on LK. Compare identical field and lattice masks.
- 1. Replace masks with ranks divided by 16 in LK for interior texture. Separately try forward Farnebäck on two masks. Test wrong direction and missing texture.
- 2. Keep LK as parent to isolate stabilization. Align its previous estimate and average equally, or substitute the global shift where round-trip disagreement exceeds two pixels. Check rapid motion.
- 3. On LK compare five equally weighted trajectories (nominal, speed ±15%, angle ±10°) to a Gaussian using displacement-matched nominal variance. Report Brier and reliability. These outputs describe echoes only.
- 4. Compare combined with a two-scan upstream trend on LK, with gain 0.5 and 15-minute half-life. Independently test a lead-dependent Gaussian width. The hypothesis is that uncertainty grows with lead. Check small cores and false alarms.
- 5. Freeze by selection results. Use maximum 9×9 FSS among arms with central and rank-9 CSI no worse than .01 below either persistence or combined. If none qualify use combined as reference. Break ties by lower radar Brier then name. Report best unconstrained and evaluate the frozen exploratory challenger even if the trust gate fails. No use of confirmation for retuning.

Score 66×66 with an eight-pixel halo. Weight inner 16 square 60% and disjoint ring 40%. Apply coverage ≥0.5 and ordinal rank ≥5, ≥9. Record paths outside the 328 square, extending the edge estimate only as a flagged forecast. Report a common supported sensitivity. Compare pooled scores, storm bootstrap (5,000 pairs, seed 62), worst-event deletion and common-target sensitivity. For trust require +.01 FSS over both controls, the CSI safeguards, paired intervals favoring gains and no reversal dropping any event. Direction requires independent labels across ten events, 95% coverage, ≥5% median endpoint gain, no loss within 30°, ≤5% p90 degradation. Synthetic and proxy direction tests are separate. No proxy qualifies for release.

Transfer is exploratory even if strict support fails. Freeze on radar alone before evaluating rain. Compare matched chronological Coast predictions using complete centered targets, Brier first, RPS and fixed or earlier-fit F1 cutoffs with precision and recall. Protect receipt replay from revised inputs. Keep all serving files unchanged.
