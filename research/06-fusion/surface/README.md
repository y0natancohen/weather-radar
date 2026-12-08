# Surface observations and actual rainfall

**Keep the existing alerts.** The delayed coastal wind vector gave a small, repeatable 15-minute radar-skill improvement over the previous best on familiar winters. A full-horizon wind adjustment degraded one-hour skill. Counting rain directly at a gauge gave a different answer from scoring later radar echoes. The probability and threshold improvements seen in an earlier winter failed to replicate conclusively on the two newly reserved periods.

## Historical feeds that worked

The public IMS Meteorological Database's date-range export returned historical ten-minute records in JSON for Tel Aviv Coast (178) and Bet Dagan (54), including rain, RH, wind speed/direction, and Bet Dagan station pressure. Its one-minute archive uses **299** for Coast and **212** for Bet Dagan. These web-export routes worked without an account. The separate versioned station API requires a token. The web export can change independently. We requested winter clock, converted local forecast times to fixed UTC+2 before matching, and modeled a 30-minute station publication delay with a 60-minute sensitivity. Historical files may incorporate revisions and don't record when each original reading first arrived. [IMS archive UI](https://ims.gov.il/en/data_gov) · [Versioned API instructions](https://ims.gov.il/en/ObservationDataAPI) · [Gauge measurements and ten-minute accumulation semantics](https://ims.gov.il/en/CurrentDataXML)

- [Working ten-minute archive query, both stations](https://ims.gov.il/en/envista_station_all_data_time_range/178&54/Rain&RH&WS&WD&BP/202512010000/202512010610/1/W/C/M/W)
- [Working one-minute coast gauge query](https://ims.gov.il/en/envista_station_data_time_range/299/Rain_1_min/202612071400/202612071601/1/W/C/M/W)
- The coastal gauge and Bet Dagan pixels use documented live coordinates, about 2.5 km from the house for Coast. Some archive metadata place Bet Dagan one radar row farther north. This affects how precisely the second gauge can be collocated. A gauge at neither station measures rain at the home.

## Does a station improve the radar field?

All methods start from program 04's growth-corrected radar probability field. The reference here is the prior research best. Development included 543 common starts, selection 580, and the winter used for diagnostics 191. The latter winter had been scored in the earlier program. The test of the combined new system on new windows is separate.

| Method | 15-minute weighted CSI change, selection |
|---|---:|
| Recent gauge rainfall at the two stations | −.00274 |
| Recent change in the coast rainfall rate | −.00357 |
| Coastal relative humidity and its tendency | +.00074 |
| One-hour station pressure tendency | −.00138 |
| Learned multivariable residual adjustment | −.01013 |
| Motion adjustment using coastal wind and radar velocity | +.00233 |

The wind adjustment gained .00886 in the previously used winter (paired two-day 95% interval +.00015 to +.01806), .00412 at 30 minutes and **lost .01381 at one hour**. At 60 minutes of simulated publication delay rather than 30, the 15-minute gain shrank to .00588. The winning scalar extrapolated the radar vector 10% away from the coastal surface vector. A radar-speed-only adjustment lost .00258 on selection; using wind from 24 hours earlier lost .00126. The subsequent bounded version applies the wind correction only to 15–30-minute scan leads. It matched the radar reference at 5, 10 and 60. In the reused winter, removing 71 central false positives and rescuing 24 misses came with 23 new false positives and 22 new misses. Each new error is recorded with its prior and later radar sequence and the available coastal measurements. [Original verdict](blind.json) · [Velocity and stale-data controls](ablation-blind.json) · [Changed pixels and gauge cases](changed-cases.json)

## Independent ground-truth experiment

Rain is the recorded **millimetres accumulated** by a tipping gauge. A positive total means measurable rain during the interval. Gauge thresholds do not label unmeasurably light drizzle. The five-minute endpoint uses the **five explicit one-minute readings ending at t+11 through t+15**, so the label describes (t+10,t+15]. All five numerical readings must exist. A missing reading, failed transfer, or absent radar input never supplies a dry label. For ten-minute targets, require a numerical station record. Summing ten consecutive minute readings exactly reproduced all 172 collocated ten-minute coast totals in the separate complete-input check, including 164 explicitly dry and eight positive totals.

Fit point, spatial 3×3 mean, 5×5 max, temporal max, and space-time mean threshold rules on development. Also fit regularized logistic models of point radar, pooled radar, and pooled radar plus station variables. The probability winner was chosen by selection Brier; the best categorical aggregation was chosen among the fixed rules by selection CSI. Fit all numerical thresholds on development. The latter two winners were frozen before the reused winter and the new winter/autumn comparison. CSI for a short interval can change markedly with one wet observation.

| Coast +15-minute endpoint, core starts | Wet / total | Point at .35, hits / FP / misses | Frozen time-max | Frozen space-time logistic |
|---|---:|---:|---:|---:|
| Selection (2025–26) | 21 / 580 | 14 / 14 / 7 | 15 / 9 / 6 | 13 / 8 / 8 |
| Earlier 2024–25 winter | 5 / 191 | 4 / 4 / 1 | 5 / 3 / 0 | 5 / 2 / 0 |
| New Oct–Nov 2025 and Mar–Apr 2026 | 8 / 156 | 6 / 5 / 2 | 5 / 5 / 3 | 5 / 5 / 3 |

In the two newly reserved blocks the logistic probability score improved from .04248 raw Brier to .03171; the two-day-block 95% interval for the reduction was −.000007 to +.02241. Its binary CSI fell from .462 to .385. On March 25 at 18:00, the original point forecast detected the coast rain, but pooling cut the score from .409 to .217 and removed the alert. The coast gauge had recorded 0.5 mm in the preceding available half hour. The independently checked thresholds do not support deployment. Including every origin with all four radar inputs increased coverage from 156 to 172; all 16 additional gauge intervals were dry. The extra cases left the wet counts and alert comparisons unchanged. [Frozen thresholds](gauge15-lock.json) · [Development, selection, and earlier winter](gauge15-results.json) · [Fresh outcomes, exact valid timestamps and uncertainty](fresh-gauge-results.json)

For the separate first-ten-minute endpoint pooled across Coast and Bet Dagan, adding all delayed station variables improved Brier from .03525 to .03320 on selection and .01390 to .01343 on the reused winter. In the new 312 station–time cases (18 wet), Brier was .03768 for radar only and .03778 with stations. The station model removed one false alarm at the cost of one more missed wet interval. The paired 95% interval for probability improvement was −.00800 to +.00811. [Ten-minute model results](gauge-models.json) · [New comparison](fresh-gauge-results.json)

At the coast on 7 December 2026, 14:00–16:00 local time, the 24 matched five-minute intervals included one with 0.1 mm ending at 15:50. Its endpoint radar pixel was dry. Three other intervals had a radar echo at their endpoint and zero ground accumulation. Twenty intervals were dry in both sources. The single scan samples an instant, the gauge integrates over five minutes, and the window was chosen to illustrate an observed gauge tip. [Actual readings and matched scans](gauge-verification.json)

## Reproduction

Use the project's existing radar evaluation Python. Run acquire.py and minute_archive.py to obtain archive data and hashes; export.py writes the lagged feature map for reuse. study_surface.py performs station-feature selection and confirmation; an existing lock triggers frozen verification. ablate.py isolates the velocity components. gauge.py, surface_truth.py and gauge15.py run the two direct rainfall studies. fresh_ground.py evaluates only the locked gauge models on the root's new windows, and diagnose.py saves every changed gauge alert plus harmful winter wind-pixel changes. Local raw data caches are ignored by Git.

## Second independent autumn panel

The same locks were checked on 254 radar-complete three-hourly starts from 12 October through 22 November 2026. At the +15-minute coast endpoint, only two five-minute gauge bins were wet. All three locked alert models detected both and issued one false alert. The logistic model reduced Brier .003787 to .002191; the paired interval for improvement (−.000028 to +.00415) included zero. In the separate ten-minute two-station comparison, 2 of 508 observations were wet. Both models detected both. Adding station variables increased false alerts from three to five and raised Brier from .00368 to .00386. [Exact scores and wet timestamps](season-gauge-results.json)

On 7 December at 16:34 local time, the historical minute export returned readings through 16:15. This single lag measurement of 19 minutes supports distinguishing measurement time from usable time. [Request and latest actual record](live-minute-check.json)

## Higher-power true rain verification

To avoid basing the decision on eight wet gauge outcomes, we evaluated the same locked five-minute Coast models at *every* positive gauge bin in the initial two confirmation periods and a deterministic 1/30 sample of dry bins. There were 289 positive, 15,809 dry, and six incomplete gauge bins within the predeclared windows. All positives and 523 dry bins were selected. Usable radar covered 279 positives (96.5%) versus 398 sampled dry bins (76.1%). Every one of the ten wet exclusions had a missing IMS graphic; the 125 dry exclusions had 84 unsupported graphics and 41 missing files. The following estimates describe cases with supported inputs. Differences in coverage and sampling noise from the dry stratum limit population inference. The dry contribution to weighted metrics was multiplied by 30. Point intervals use 2,000 calendar two-day block resamples and condition on this fixed dry sample. The dry false-alert counts below are actual observed sampled cases.

| Locked 15-minute forecast | Hits / 279 wet | False alerts / 398 sampled dry | Weighted CSI | Weighted Brier | First wet bin detected / 45 observable starts |
|---|---:|---:|---:|---:|---:|
| Prior research point radar | 224 | 11 | .368 | .01701 | 30 |
| Learned space-time pooling | 208 | 9 | .379 | .01486 | 23 |
| Maximum of +10 and +15 scores with development-set cutoff | 213 | 8 | .410 | .02050 | 24 |

Pooled logistic improved Brier by .00215, paired 95% interval +.00023 to +.00437. Its CSI gain was uncertain (−.056 to +.174). The time-max CSI interval was likewise broad (−.030 to +.194). The logistic alternative changed 40 classifications: 25 new misses and nine recovered wet intervals, plus two new false alerts and four corrected sampled false alerts. Distinct rain episodes were separated by more than 30 minutes between positive bins. First-bin detection worsened for both alternatives. The point baseline detected rain at some time in 33/45 observable episodes; both alternatives detected 31/45. The test supports pursuing probabilistic pooling, retaining the current alert and explicitly tracking onset recall. [Preregistered sample design](enriched-registration.md) · [Full weighted and raw results, case changes, and episode counts](enriched-results.json) · [Frozen sample](enriched-design.json) · [Frame availability](enriched-manifest.json)

The additional onset-directed experiment found a consistent precision/recall tradeoff and strong variation between winters. In the new autumn wet-enriched panel, the pooled rule detected 12 of 15 episode starts versus 11 for point; both had lost more onset cases in the earlier development panel. A modest change to pooled probabilities reduced binned reliability error but remained uncertain for Brier and was poorly supported on higher-risk dates. [Independent onset and probability study](onset/README.md)
