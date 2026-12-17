# Should we promote the GPS model?

**Keep the current release.** The new GPS models improve the older historical comparison. With input receipt times enforced on the later storms, both GPS candidates have worse future rain probabilities than the Coast expert. The joint model also retains that expert. The standalone model would simplify serving if it reached parity.

## What we measured

The [original study](RESULTS.md) covers 561 Coast issues. It informed the model choices. The calibration replay uses December 12–17 Coast observations. Every scored target has five explicit minutes from −2 to +2. We preserved the December 15 06:00 UTC split and six dry hours. Each horizon gets a threshold that maximizes F1 on earlier predictions with the higher threshold winning ties. Earlier fitting excludes any issue whose +62 minute observation reaches the gap. The previously published thresholds saw these dates, so we refit the current predictor on the same earlier issues for a fair diagnostic.

| Panel | Issues | Earlier fit | Gap | Holdout |
|---|---:|---:|---:|---:|
| [Exact radar times](calibration-strict.json) | 569 | 265 | 28 | 276 |
| [Allow older complete sequences](calibration-extended.json) | 1,158 | 543 | 78 | 537 |

The second panel includes the first. Of 1,236 scheduled issues, the most recent usable quartet ended 10 minutes before issue in 569 cases, 15 in 350, 20 in 172 and 25 in 67. We advanced the projection by the corresponding number of radar steps. We excluded 78 issues without a complete sequence. These exclusions are separate from the 78 gap issues. The regional Now control on older scans simulates an extended policy. The actual grid requires ten-minute scans. On the exact panel all 568 overlapping archived Now probabilities matched within 1e−12. Coast future probabilities come from the verified motion-corrected archive. Its underlying direct inputs do not all have recoverable receipt times.

## Future probability quality

Lower Brier is better. Each future lead gets equal weight. The last column applies an additional monotone probability calibration to each model, fitted only on the earlier block of the extended panel. Binary threshold selection alone leaves every probability unchanged.

| Predictor | Original 561 | Exact holdout | All extended issues | Extended holdout | Extended holdout after probability calibration |
|---|---:|---:|---:|---:|---:|
| Regional radar control | .192884 | .097820 | — | .117535 | — |
| Current Coast | .120410 | **.075322** | **.054291** | **.083689** | **.081203** |
| Joint GPS | **.117125** | .079331 | .056662 | .090154 | .088938 |
| Standalone GPS | .117745 | .082330 | .058742 | .094588 | .092062 |
| Trajectory alone | .118027 | .086061 | .060666 | .098493 | .094247 |
| Standalone with four GFS fields and older stations | .117766 | .085418 | .060349 | .098116 | .095217 |
| Standalone with training means for missing inputs | .117745 | .082284 | .058711 | .094501 | .091879 |

Standalone uses 90% trajectory and 10% random forest. The joint variant additionally applies 25% of the Coast residual with distance decay. The standalone rain and intensity estimates do not use either old probability forecast. The research harness still loads both controls for comparison. Removing those loads is a separate serving step.

At +60 the extended holdout Brier was .108556 for current Coast, .121322 for joint and .129457 for standalone. The joint and standalone models did better on five-class intensity RPS, scoring .06092 and .06274 against .06814 for the current release across future leads. These scores describe one gauge over a small number of storms. They do not establish citywide performance or statistical equivalence.

## Binary rain decisions

The extended holdout has 532 verified Now windows, 529 at +15, 526 at +30 and 520 at +60. The cutoffs in this table use only the earlier fit. Precision, recall, F1, false positives and misses use only the holdout.

| Lead | Predictor | Cutoff | Precision | Recall | F1 | False alarms | Misses |
|---|---|---:|---:|---:|---:|---:|---:|
| Now | Current | 14.09% | .702 | .850 | .769 | 36 | 15 |
| Now | Joint | 54.67% | .740 | .740 | .740 | 26 | 26 |
| Now | Standalone | 54.67% | .740 | .740 | .740 | 26 | 26 |
| +15 | Current | 14.60% | .551 | .980 | .705 | 79 | 2 |
| +15 | Joint | 16.08% | .551 | .990 | .708 | 80 | 1 |
| +15 | Standalone | 14.27% | .536 | .980 | .693 | 84 | 2 |
| +30 | Current | 7.61% | .385 | .989 | .555 | 150 | 1 |
| +30 | Joint | 12.20% | .441 | .989 | .610 | 119 | 1 |
| +30 | Standalone | 17.66% | .459 | .947 | .619 | 106 | 5 |
| +60 | Current | 7.79% | .288 | .955 | .443 | 210 | 4 |
| +60 | Joint | 5.69% | .313 | .944 | .471 | 184 | 5 |
| +60 | Standalone | 3.14% | .300 | .944 | .455 | 196 | 5 |

The decision pipeline also refit thresholds on **all** eligible later predictions including the dry gap. Joint cutoffs were 53.73%, 34.95%, 44.63% and 32.70%. Standalone cutoffs were 53.73%, 34.13%, 43.87% and 61.05%. These full-data cutoffs have no independent test here. The difference from the earlier fit shows sensitivity to the storm sample. No thresholds were activated.

## Availability and controls

- Every input revision had to arrive by issue time. We selected the latest complete 60-minute Coast series ending 20–50 minutes earlier. We excluded Coast features in 65 issues. Each METAR needed a usable weather code or an observed CAVOK report, and an age of 20–120 minutes. There were 472 issues with no eligible airport report.
- All 1,161 GFS revisions lacked low cloud. The original model therefore disabled GFS throughout this replay. The four-field refit masks low cloud during training and inference. It uses available precipitation, humidity, wind and CAPE. It also allows native stations up to 75 minutes old, taking five-station coverage from zero to 1,071 issues. This comparison changes two factors together.
- Missing groups are neutralized for trajectory experts. The forest sees the encoded zero inputs and availability flags. The earlier training set had no full outages. A separate sensitivity run used training means for missing features and retained the availability flags. The result changed little.
- The probability experiment fits a positive slope and intercept on log odds with a quadratic penalty toward the identity. We tested one map per horizon and one shared across future leads. See both JSON files for parameters and scores. The shared map helped the current reference most among these options by final score. It was fitted after the original benchmark. Do not backdate it to that benchmark or reuse the untransformed release thresholds.
- The decision pipeline checks the historical submission against the older Phase 51 incumbent. Its pending-approval status does not establish superiority over the current Coast motion model. The JSON reports both the refitted controls and diagnostics with current published cutoffs. The latter have seen the holdout.

## Reproduce

Follow the [location setup](README.md) for the verified benchmark directory `V2` and prepared GPS cache `GPS`. Keep private data in an ignored directory `CAL`. Use the original December 17 Coast ledger export from [the motion study](../coast-transfer/DECISION.md) as `LEDGER`. Use [export_native.py](export_native.py) on the ledger host to stream the read-only weather export to `$CAL/native.json.gz`. No private packet goes into Git.

```sh
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
s=research/location
uv run --locked python "$s/replay_scans.py" "$LEDGER" "$CAL/extended.npz"
uv run --locked --with scikit-learn==1.7.2 python "$s/receipt_calibration.py" "$V2" "$GPS" "$CAL"
uv run --locked python -m unittest discover -s "$s"
```

The run checks both original submission hashes, the Coast decision archive, the native input digest, radar image hashes, exact scan overlap and the four-lead decisions against the benchmark pipeline. Compare the generated strict and extended reports with the linked results. Keep receipt-specific issue distributions separate from historical submission files.
