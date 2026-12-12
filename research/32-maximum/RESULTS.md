# Expanded Tel Aviv rain archive

The gauge export contains 1,739,345 direct minute observations, spanning 2021-12-01T04:01:00+00:00 through 2026-12-08T08:05:00+00:00 with gaps. The deduplicated radar export contains 57,026 usable origins, across the requested forecast leads.

The final +15 fit uses 234,371 distinct forecast target minutes on 598 local dates from 2024-02-05T18:35:00+02:00 through 2026-12-08T09:04:00+02:00. February 1–28 and November 23–December 6, 2026 remain reserved. Windows crossing a holdout boundary are excluded. Historical scores simulate a forecast fit separately before each test calendar, excluding later observations. The final saved research fit uses all eligible dates outside those calendars.

| Measured class | Previous training at +15 | Expanded on the original five-minute clock | Expanded on every minute | Dates contributing to the expanded fit |
|---|---:|---:|---:|---:|
| Dry | 1,392 | 46,089 | 230,453 | 598 |
| Very light rain | 43 | 145 | 748 | 99 |
| Light rain | 32 | 90 | 486 | 73 |
| Moderate rain | 106 | 305 | 1,449 | 89 |
| Heavy rain | 96 | 248 | 1,235 | 63 |

Among measurable +15 training windows since December 2023, valid radar covers 748 of 1,248 Very light cases (59.9%) and 486 of 792 Light cases (61.4%). Denominators exclude the two reserved calendars and their crossing windows.

Each forecast uses the most recent four-frame radar sequence, simulated available ten minutes after its final scan. Between scans we retain the last radar projection for up to four additional minutes and verify the exact target gauge minute. Five forecasts from the same radar sequence share inputs. Different leads often verify on the same observed minute. Counts above refer to one lead only.

For each positive target minute, verification uses the measured sum across five centered minutes. The wet classes correspond to 0.1, 0.2, 0.3–0.6 and at least 0.7 mm. A zero increment in the target minute receives Dry. Five directly observed minutes are required. This evaluates measurable amounts at Tel Aviv Coast. Below-resolution precipitation at home remains unverified.

Expanded training uses six bins of projected radar coverage and anchors class prevalence to all fully observed training gauge windows. Each bin shrinks toward the training class frequencies. This correction addresses differences in class prevalence between the archive and the gauge clock. The choice of which radar frames survive within each class may still introduce bias.

## Same 963 historical +15 forecast origins

Scores are weighted ranked probability errors on five ordered classes. Smaller is better. The smaller model uses the same revised labels and the previous training dates and inverse sampling weights. Growth uses the existing calibrated probability with a training-only wet intensity mix. The original 963 test origins and their weights are preserved for each horizon.

| Lead | Expanded error | Smaller model error | Gain vs smaller model (paired 95% interval) | Gain vs growth mixture | Gain vs constant | Gain vs same method, original dates |
|---|---:|---:|---:|---:|---:|---:|
| +5 | 0.010828 | 0.009645 | -12.27% (-20.13% to -8.27%) | -14.20% | +13.92% | +0.29% |
| +10 | 0.010896 | 0.009454 | -15.25% (-19.53% to -12.31%) | -13.36% | +13.54% | +0.29% |
| +15 | 0.011009 | 0.009558 | -15.19% (-18.66% to -12.41%) | -15.53% | +12.64% | +0.46% |
| +30 | 0.011657 | 0.010477 | -11.26% (-16.40% to -4.97%) | -9.67% | +8.21% | -0.34% |
| +60 | 0.012250 | 0.011849 | -3.39% (-10.13% to +5.45%) | +2.49% | +3.53% | -0.92% |

An exploratory variant kept the original calibrated growth wet probability and estimated the four wet intensity shares from the larger archive. At +15 its RPS was 0.009479, versus 0.009530 with fixed training shares. Relative gain +0.54%, paired interval +0.28% to +1.02%. This variant was introduced after an intermediate replay on these calendars.

## Every supported minute in the reserved calendars

These unweighted replays include minutes between scan times. Scores are conditional on complete archived radar inputs and observed gauge windows. Historical frame publication times are unavailable.

| Calendar (+15) | Usable target minutes | Dry | Very light | Light | Moderate | Heavy | Gain vs smaller model |
|---|---:|---:|---:|---:|---:|---:|---:|
| february | 31,913 | 31,790 | 35 | 16 | 62 | 10 | -5.12% |
| november | 17,773 | 16,968 | 122 | 92 | 266 | 325 | -16.04% |

## Model decision

The monthly replay trained only on earlier weather and scored 2,957 targets on 88 wet dates. The expanded radar model gained 14.47% over earlier class frequencies. The separate intensity-only comparison held the probability of rain fixed. The expanded wet mix scored -2.52% relative to fixed shares across 839 targets on 32 wet dates. Keep calibrated growth with fixed wet shares as the reference for new trials. The larger archive remains the dataset for future training and evaluation.

## Earlier observations

The [historical Israeli government rain archive](https://data.gov.il/he/datasets/meteorological_service/1minrain/4d3d86b7-e3a8-4e67-844f-ca5d4bb56052) contributed 32,285 separate records on 691 dates from 2009–2021, with 4 explicitly written zeros. Its omitted minutes have unknown rainfall. One April 2021 storm disagreed with ten-minute totals. The five-class training set uses the modern direct observations.

## Reproduction and provenance

Run gauge.py, external.py, backfill.py, retry_radar.py, radar.py, run.py, rolling.py, gauge_backup.py, export_pairs.py and report.py in that order in the project's evaluation Python environment. Archive collectors cache observations and receipts. The two official data sources are the [IMS minute observations](https://ims.gov.il/en/ObservationDataAPI) and [radar products](https://ims.gov.il/en/node/179). The radar product under test is the public timestamped GIS image. The official historical bulk service requires an access request. The gauge and radar inventories give the available ranges and gaps. The backfill prioritizes all measured wet training targets, sampled dry controls and full holdout calendars.

[Paired dataset with UTC timestamps, radar features, measured amounts, labels and splits](pairs.csv.gz) · [Gauge inventory](gauge-inventory.json) · [Radar inventory](radar-inventory.json) · [Class counts and dates](coverage.json) · [Scores](scores.json) · [Full-minute results](dense.json) · [Gauge-only fallback](GAUGE_BACKUP.md) · [Rolling monthly verification](ROLLING.md) · [Five-class model](model.json)
