# Tel Aviv rain forecast research guide

Use [one Coast dataset with chronological roles](research/coast-history/SPLITS.md). The 561 benchmark issues determine the official RPS. A further 656 matched issues supplied the rain cutoff fit. The [eligibility audit](research/coast-history/ELIGIBILITY.md) found no new benchmark issues under those rules.

For current model roles, the five-minute evaluation contract and the next experiment, start with the [research roadmap](RESEARCH_ROADMAP.md). The original +15 protocol and its prospective ledger remain reproducible below.

## What counts as truth

For a forecast at 13:00 require every minute-ending gauge depth from 12:58 to 13:02. Compute each of the three consecutive three-minute sums and divide the largest by three. The unit is mm/min. Use Dry at zero, Light above zero, Moderate from 1/24, Heavy from 1/6 and Violent from 5/6. Only information available at issue may enter the prediction. Verify Now after two more minutes.

Use [the registered benchmark](research/coast-benchmark/DECISIONS.md) to compare calibrated probabilities on this common outcome. Each of four lead times and each of four cumulative probability boundaries has equal weight. Keep the original training objective if useful. Translate other targets using training data only before submitting.

## Historical +15 study

The rest of this guide records the earlier accumulation experiment. Its eligibility, classes and promotion rules apply only when reproducing that work.

### What we wanted to predict

Someone in Tel Aviv deciding when to go out needs probabilities at a specific place and time. Every five minutes, issue probabilities for the five-minute total around each target timestamp. The official model covers +15 minutes. Evaluate +5, +10, +30 and +60 separately when developing other leads. A good +15 result alone cannot qualify an hour-ahead forecast.

Show five mutually exclusive percentages in this order: dry, very light rain, light rain, moderate rain, heavy rain. They sum to 100% before display rounding. The sum of the last four gives the probability of measurable rain. A rain-window alert, cloud cover and radar echo at a pixel answer different questions. Keep those as separate products. The original radar-map study gave 60% weight to central Tel Aviv and 40% to the surrounding area. The current primary comparison is a point forecast at Tel Aviv Coast. A home forecast verified against that gauge is a spatial proxy. [Forward test](research/38-forward/README.md)

### Historical total labels

Sum the five IMS gauge readings from two minutes before the target through two minutes after it. For 13:00 this means 12:58–13:02 inclusive. A single wet neighbor counts even when 13:00 is dry. Require all five readings. Missing or invalid windows have no label. Use the same targets at every lead, including Now.

| Five-minute total | Class |
|---|---|
| 0 mm | Dry |
| 0.1 mm | Very light |
| 0.2 mm | Light |
| 0.3–0.6 mm | Moderate |
| 0.7 mm or more | Heavy |

Use the [shared target implementation](research/rain_target.py) for training, scoring and champion comparisons. Require the target ID `rain_sum_m2_p2_v1` and matching verification keys before comparing models. Discard historical single-minute and peak scores for decisions. Both evaluation changes and champion updates require explicit user approval.

The neighboring observations are available **only for labeling**. Keep absent readings unknown. Record the scan time, issue time, target time, site, lead, probabilities, input availability and observation receipts. Group repeated forecasts sharing a scan or storm in evaluation. Report usable coverage and class counts alongside archive dates. The expanded archive contains about 1.74 million direct gauge minutes with gaps, and 57,026 radar origins. Those counts describe different units. [Dataset and measurement limits](research/32-maximum/RESULTS.md)

## Which weather matters

**Active weather is the primary population.** At issue time, include a forecast if any of the local projected radar signals is positive or the delayed gauge recorded rain in its trailing hour. Incomplete gauge history also keeps the forecast eligible. This includes dry breaks, radar false alarms and showers that have not reached the gauge. Classifying days from their eventual rain is useful for diagnosis only.

Score active wet and active dry times separately. Look at starts, continuing rain, lulls, endings and the first supported wet time in each storm. Audit quiet periods for missed wet targets. On fully observed dry days, report mean rain probability and the fraction of available forecasts at or above 10%. Use a separate slice for issue-time disagreement between radar and gauge. Show its sample counts and which signal was positive. Disagreement and a forecast near 50% are different definitions of uncertainty. When studying probability bands, define them using a frozen reference model so every candidate is judged on the same cases. [Active-weather study](research/36-active-weather/RESULTS.md) · [Transition diagnosis](research/37-transitions/DIAGNOSIS.md)

## How to train

* Start with all eligible training weather, including quiet periods. Full training weight outperformed reducing quiet weights to 10% or dropping them in the historical comparison. Give unsettled weather priority in selection and reporting.
* Preserve occurrence frequencies. The sampled historical design kept all supported wet targets and roughly one in 64 dry targets on the five-minute grid. Those weights apply to the historical exact-minute target. For five-minute totals, prefer continuously requested calendar blocks and report coverage. Show the full supported grid separately to diagnose archive bias. An exhaustive grid does not need sampling correction unless deliberately reproducing the sampled benchmark.
* Fit new probabilistic adjustments with sampling-corrected ordinal ranked probability score (RPS), using equal weights on its four intensity thresholds. Do not balance labels to 50/50 or give heavy rain extra weight by default. If using balanced minibatches, correct their contribution to the objective and check calibration against the actual deployment frequency.
* Use inputs available at issue. The frozen setup uses four radar scans spaced five minutes apart, ending ten minutes before issue. Simulate the gauge reporting delay with an hour ending 20 minutes before issue. For live runs record actual availability. A missing feed must be distinguishable from a valid zero.
* Keep a simple reference. The official calibrated-growth champion maps one projected radar score to rain probability and uses fixed conditional wet-intensity shares. The paired challenger adjusts occurrence and intensity with radar and delayed gauge data. The historical champion predates direct ordinal training. [Frozen model](research/37-transitions/lock.json) · [Training-objective trial](research/34-ordinal/scores.json)

## Original +15 champion evaluation and promotion rules

**Primary metric: normalized RPS on active weather at +15.** For each of the four boundaries (at least very light, light, moderate, heavy), compare the forecast probability with the observed yes/no indicator. Square the error and average the four results. Zero is perfect. A confident prediction two classes away crosses two boundaries. Report raw RPS and relative reduction against the same baseline. A 1% reduction in error is different from a one-percentage-point change in forecast rain probability.

1. Register the target, issue-time gate, dataset version, dates, proposed feature changes and decision rule before looking at results. Train on earlier dates. Keep storms together, allow gaps for feature and label windows, and freeze the selection winner before confirmation. For additional historical evidence, replay successive time blocks with training strictly before each block. Report scores that include training dates as descriptive.
2. Compare all candidates on identical sites and issue times against both the official champion and the strongest historical challenger. If a new source reduces coverage, report common-case skill and performance across the original eligible clock, including what the operational model would do when that source is missing.
3. Select on active RPS. Require a wet-target improvement and no deterioration in active dry RPS or mean forecast rain probability on active dry targets. Report calibration against observed rain frequencies, the conditional very-light/light Brier score, wet-target performance per storm, and storm counts. Check quiet misses, fully dry days and mixed days. Brier scores by threshold help localize an RPS change. Older binary CSI is useful for thresholded radar alerts.
4. For promotion, repeat the gates on independent confirmation, preserve very-light/light skill, and avoid increases in fully dry-day mean risk or 10% alert frequency. Use paired seven-calendar-day resampling for the 95% interval of active-RPS gain; its lower bound must be positive. Report how many storms improved and whether one long storm dominates. Keep the official model if evidence is inconclusive.
5. Keep the forward comparison frozen for December 9, 2026 through February 28, 2027, Israel time. Record predictions before outcomes, exclude episodes spanning the start, and report gaps and missed storms. No backfilled forecasts. Further challengers need their own prospectively frozen comparison. [Decision protocol](research/37-transitions/PROTOCOL.md)

## Findings from the original +15 study

The radar-and-gauge challenger leads the official champion by 0.87% on pooled active RPS after its training period. The 13 reviewed confirmation storms gave a 0.79% gain with a 95% interval from a 3.01% loss to a 4.50% gain. The official champion won wet-target comparisons on three additional archive-gap storms. Those dates had appeared in earlier research. Keep both model roles explicit. [Historical results](research/36-active-weather/RESULTS.md) · [Additional storms](research/37-transitions/freshness.md)

Storm losses highlighted delayed evidence. On 14 wet targets from seven losing storms the delayed gauge hour still showed dry. A probability floor recovered four storm wins but raised false rain probability on dry breaks in selection. Test whether radar evolution or a fresher independently available signal can distinguish approaching showers from echoes that dissipate. Compare the sequence before and after each error, using future information only to explain it.

Try one interpretable change at a time: tracking and decay, neighborhood or coastal calibration, rain-onset versus rain-ending adjustments, or bounded changes to wet-intensity shares. Evaluate satellite, wind, humidity, pressure, lightning, other gauges and numerical forecasts by adding and removing each source on matched cases. Check delivery lag, historical coverage, versions and a practical live access path. Several additions helped on selection and reversed on other dates in the earlier radar-echo task. Re-evaluate promising sources against the current gauge target. [Earlier multi-source trials](experiments_log/06-fusion/RESULTS.md)

For every round, save the protocol, runnable experiment, model/input versions, per-split scores, error analysis and decision, including failed trials. Keep a comparable progression series within each metric and split. Name the dataset and baseline on any plot. A new metric or population starts a new series. Keep the location file, operational database, raw home forecasts and credentials private.

In the first disagreement-focused trial, adding neighborhood contrast improved wet-target error but worsened dry-target error. On the disagreement slice, 106 of 108 sampled cases had radar activity and a dry delayed gauge. Two cases supported the opposite direction. The existing challenger retained the historical lead. [Experiment and counts](research/39-ambiguity/RESULTS.md)
