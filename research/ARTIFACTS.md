# Research artifacts and sources

The release contains the forecast code, frozen model parameters, study protocols, experiment ledger, reported scores, historical forecast tables, and the prepared observations needed for the current retrospective comparison. Live home forecasts, private location settings, and credentials stay on the collecting machine. The public historical observations identify the Tel Aviv Coast weather station. [Development log](../experiments_log/README.md) · [Storm evaluation](33-storms/RESULTS.md) · [Forward-test setup](38-forward/README.md)

## Prepared replay data

The Israel Meteorological Service (IMS) supplied the radar and station measurements. IMS owns the underlying data. The project decoded the radar overlays, derived forecast features, aligned observation times, and generated verification labels. IMS permits redistribution subject to its terms, including attribution for original observations. The forecast and its evaluation are produced by this project. [IMS terms of use](https://ims.gov.il/sites/default/files/inline-files/termsofuse_en.pdf) · [IMS radar](https://ims.gov.il/he/RadarSatellite) · [IMS observations](https://ims.gov.il/en/ObservationDataAPI)

| Artifact | Contents | SHA-256 of the compressed file |
|---|---|---|
| [gauge.csv.gz](32-maximum/gauge.csv.gz) | Observed Tel Aviv Coast minutes and measured increments in mm | `7f1a01da7061130795b603837457cec1a5acbd0577aa67f52ebb104cf3dc18b5` |
| [radar.csv.gz](32-maximum/radar.csv.gz) | Projected radar features indexed by scan and forecast horizon | `be515eb7086edb96489fae458c5cb9b6a352571a3ed5ea286ed7ff700d1c1c95` |
| [pairs.csv.gz](32-maximum/pairs.csv.gz) | Issuance, target, radar features, gauge verification, class, and historical partition | `93db980d38e3368acbffff7d645f9faa278e0aab47d409c80bc895f799d46065` |

The frozen model file specifies the calibration coefficients and wet-class shares. A four-image IMS radar sequence from February 5, 2024, under `32-maximum/backfill-cache/` accompanies the test that compares live radar extraction with historical features. [Model lock](37-transitions/lock.json) · [Digest and live parity test](38-forward/test_live_inputs.py)

## Raw sources and earlier experiments

To inspect acquisition methods and regenerate data from available source records, follow the acquisition sequence in the expanded archive report. The gauge and radar inventories record the dates and coverage used in the release. Historical replay from the prepared data works offline. Rebuilding raw inputs depends on upstream retention and availability. [Archive and acquisition sequence](32-maximum/RESULTS.md) · [Gauge inventory](32-maximum/gauge-inventory.json) · [Radar inventory](32-maximum/radar-inventory.json)

Earlier experiments include processed features and results for station, satellite and numerical weather inputs. Their reports describe sources and preprocessing. Researchers can reacquire raw inputs for these experiments through their respective collectors, subject to the providers’ access conditions. [Multi-source report](../experiments_log/06-fusion/RESULTS.md) · [Satellite source documentation](05-sequence/satellite-sources.md) · [GFS inputs from Open-Meteo](06-fusion/nwp/README.md)
