# Satellite and lightning experiments for central Tel Aviv

**Keep radar alone for now.** Explicit-time archive requests delivered Meteosat-12 FCI infrared and MSG water-vapour maps over Tel Aviv and the adjacent Mediterranean. The best source adjustment on week-held-out development data was a fixed-pixel infrared brightness change. Its +0.0111 development CSI gain turned into −0.0025 on selection and +0.0003 on the previously scored independent winter. The latter 95% paired two-day interval was −0.0074 to +0.0120.

## What was tested

We sampled complete radar origins at 00/06/12/18 local time. The four development weeks contained 90 accepted starts, selection 97, and the retrospective older winter 191. Infrared uses the −30/−60 minute frames and water vapour −45 minutes in UTC converted from local radar time. These are conservative simulated arrival lags. The service does not expose the original publication time to this study. The WMS returns styled grayscale brightness values. Our calculations do not estimate a cloud temperature in kelvin. [Registration](REGISTRATION.md) · [Official map service](https://view.eumetsat.int/geoserver/wms?service=WMS&version=1.3.0&request=GetCapabilities)

We geolocated the 66×66 radar grid on each satellite image. Four one-week folds on development selected amplitudes independently for each lead. Every comparison includes unchanged radar scores for missing feature pixels. A radar-only threshold shift is the control for the effect of fitting a cutoff on a small sample. Only the development winner advanced to the older winter. The table shows change in 15-minute CSI relative to the program-04 growth forecast on the same starts.

| Prediction signal | Blocked development | Selection |
|---|---:|---:|
| Radar-only cutoff control | +.0119 | −.0204 |
| Local IR brightness | −.0005 | +.0056 |
| IR brightness 0.4° offshore | +.0022 | −.0078 |
| Change in IR brightness over 30 minutes | +.0111 | −.0025 |
| IR brightness on the forecast radar trajectory | −.0043 | .0000 |
| Change in brightness along that trajectory | +.0078 | −.0133 |
| Water vapour on the trajectory | −.0015 | −.0032 |
| Joint trajectory brightness, change and water vapour | −.0029 | +.0004 |
| Three distinct IR-conditioned alert cutoffs | −.0014 | −.0122 |
| Cloud motion from optical flow on two IR images | +.0029 | +.0049 |
| Local IR texture | +.0049 | −.0107 |

The frozen brightness-change coefficient at 15 minutes was negative: the fitted adjustment suppresses alerts when the rendered image brightens. This is descriptive of the fitted parameter. It does not establish a meteorological cause. The +30 minute result also declined in the older winter (.4142 to .4106). At +60 it rose from .2490 to .2518; the change remained uncertain. [Frozen fits](freeze.json) · [Per-lead scores, intervals and case counts](results.json)

## Error analysis

On selection the frozen brightness adjustment removed 25 central false alarms, added 13 false alarms and missed 6 previously detected wet pixels. It recovered zero central misses. On the older winter it removed 17 false alarms, added 13, recovered 6 misses and introduced 3 misses. The regional +0.0003 CSI gain pooled across 191 cases masks concentrated changes: 12 of the 13 new central false alarms occurred on 30 December 2024 at 06:00. The same forecast rescued two missed pixels, illustrating the storm-specific tradeoff.

Each changed central pixel for each selection arm, and the one older-winter diagnostic arm, is linked to its radar history through +60, its forecast score before and after the adjustment, and the aligned satellite fields. [Case inventory](error-cases.csv) · [Radar and satellite image atlas](error-atlas.png)

## Lightning and new-echo initiation

The accumulated-flash-area product was available during development and selection. A visible flash anywhere in the larger coastal/offshore tile occurred at 18/90 development and 14/97 selection starts. The fitted regional flash rule reduced the radar score by .04 in a flash-positive scene. It gained .0068 on selection at 15 minutes (paired 95% interval −.0009 to +.0110). It removed 32 central false alarms and missed three previously detected wet pixels. A transparent tile does not establish sensor operation or imply dry conditions; the rule applies zero adjustment when no positive rendering is visible. The archive starts in May 2025 and cannot be evaluated on our 2024 winter. [Lightning results](lightning-results.json) · [EUMETSAT product specification](https://user.eumetsat.int/s3/eup-strapi-media/MTG_LI_Level_2_Format_Specification_12c067c926.pdf)

We also tried to start a new rain alert when the existing radar forecast had a score below .05. We fitted smoothed rain frequencies in radar-support bins, in satellite-brightness/change bins, and in their joint bins. For each model avoiding any added alerts was optimal on blocked development. The selection set had 903 radar-wet grid points beneath this forecast cutoff. The frozen models rescued none. These inputs did not justify initiating rain solely from the available coarse cloud indicators. [Initiation results](initiation-results.json)

## Additional feeds

The IMS Middle East natural-colour JPEG at 7 December 2026 15:00 returned a valid 600×600 image. Using its exact published naming scheme, separate requests for natural-colour, dust, and fog at 10 December 2025 11:00 and natural-colour at 9 December 2024 11:00 returned HTTP 404. Those checks could not establish a retrospective IMS image series. A live product cannot be substituted into an earlier forecast. [IMS satellite and radar feed](https://ims.gov.il/en/radar_satellite)

[Per-origin scalar satellite features](features.csv) include normalized local/offshore IR brightness, change, water vapour, texture, and local/broader flash fraction. Each row uses only imagery timestamped before that forecast. Blanks indicate unavailable features.

The 222 finally reserved clock times include 220 valid local IR fields, 219 valid IR time differences, 221 valid local water-vapour fields, and 221 valid lightning request results. Fifteen of those 221 lightning images contained a positive rendering somewhere in the regional tile. Missing imagery stays missing in the CSV.

### A separate daylight colour check

With the historical IMS natural-colour JPGs unavailable at the tested paths, we retrieved EUMETSAT MSG natural-colour and FCI cloud-phase RGB at local noon. Eighty-nine percent or more of the 194 requested map files arrived (178/194). We fitted normalized red–green and blue–green contrasts independently. Red–green contrast in MSG natural colour won development, including a +.0192 OOF gain; selection gained just .0005 on 25 starts and four central wet days. On the older independent winter it gained .0079 on 48 starts and five wet days (95% interval −.0397 to +.0165), saving 18 central false alerts at a cost of 5 additional missed wet pixels. The optical information is distinct from thermal brightness. The noon-only sample is too small for promotion or a night-time claim. [Daylight protocol](RGB.md) · [Daylight results](rgb-results.json) · [EUMETSAT visible/near-infrared interpretation](https://user.eumetsat.int/resources/case-studies/fog-from-po-valley-penetrates-south-alpine-valleys)

The local-IR model's selection gain declined from .0056 using a 30-minute-old image to .0048 using a 60-minute-old image with exactly the same coefficient. Neither is a measured operating latency. EUMETView advertises nearest-time support; all primary requests used exact nominal scan slots. The archived PNGs lack an original first-seen timestamp or an embedded acquisition-time certificate, which limits a strict operational reconstruction. [Lag check](lag-sensitivity.json) · [EUMETView documentation](https://user.eumetsat.int/data-access/eumetview/resources)

### Satellite estimates of surface precipitation

The H SAF H60B product combines geostationary thermal imagery with passive-microwave precipitation information. The producer lists a 15-minute repeat and 15-minute product timeliness. We requested scans an hour before each radar origin to allow additional web-map publication delay. The published legend identifies precipitation in mm/h. We used the footprint of positive-colour retrievals and assigned zero forecast adjustment where nothing was rendered. A transparent pixel alone cannot establish that it was dry. [Official producer](https://hsaf.meteoam.it/service/detail.php?product=H60B) · [Instrument timeliness](https://hsaf.meteoam.it/sites/default/files/quality_assessment/SAF_HSAF_OpRep_2024_2_0.pdf#page=20)

357 of the 378 per-origin requests returned valid maps. We compared static local precipitation support, offshore precipitation support, projected precipitation support and a version affecting only ambiguous radar scores. The latter won development, gaining .0074 weighted 15-minute CSI. Its fitted correction downweighted ambiguous predictions where transported satellite rain was visible. On selection it fell from .5141 to .5030: 49 central false alarms avoided, 45 new misses. The older winter gained .0011 (95% interval −.0006 to +.0035). We did not put this product into the new-season confirmation. [Separate registration](PRECIPITATION.md) · [Frozen fit](h60-freeze.json) · [H60B metrics](h60-results.json) · [Problematic selection pixel sequences](h60-selection-margin.json)

The independent-season input export contains 335 three-hourly origins. Local IR was available 331 times, both IR times 324, water vapour 327, and lightning imagery 318. Thirteen of the latter showed regional positive flash area. This branch produced satellite inputs only for that window; the parent performs the predeclared confirmation. [Season inputs](season.csv)

### Independent replication of the frozen regional lightning rule

On the two fresh panels we applied the development coefficients of −.04, +.04 and +.16 to the radar score at +15, +30 and +60 minutes respectively when the regional lightning image contained a flash. Missing or blank imagery leaves the forecast unchanged. Both arms use the same radar-verifiable origins. The 95% intervals resample paired two-day blocks 2,000 times within each calendar span. Undefined draws from samples with no central radar union are excluded.

| Calendar panel | Paired +15 origins | Lightning available / positive | Radar CSI | Adjusted CSI | Delta and 95% interval | Central false alarms removed | New central misses |
|---|---:|---:|---:|---:|---|---:|---:|
| Oct–Nov 2025 and Mar–Apr 2026 | 169 | 169 / 12 | .70882 | .71014 | +.00133 [−.00139, +.00417] | 27 | 13 |
| Oct–Nov 2026 | 278 | 265 / 13 | .56040 | .55623 | −.00417 [−.00548, .00000] | 4 | 7 |

On origins with all leads available (156 and 255), the +30 weighted delta was −.00124 and −.00508. The +60 delta was +.02407 [−.00619,+.07410] and −.01337 [−.04628,.00000]. In the second season the hour-ahead correction rescued 29 central misses and added 271 central false alarms. These secondary results do not support promotion of the frozen regional lightning rule. [Paired scores, intervals and changed origins](lightning-confirmation.json)
