# Tel Aviv Coast model comparison

Use `v1-preview` to compare binary rain probabilities at 15, 30 and 60 minutes. Each model gets the same input snapshots. The comparison reports one Brier score per model, averaged equally over the three leads. A strictly lower score earns **BETTER**. The verdict applies to the recovered weather in this version.

## Use the dataset

This checkout contains the tools and results. To reproduce the reported comparison, place the archived `v1-preview/` directory under `.radar-week/coast-benchmark/`. Its `manifest.json` has SHA-256 `a480f1c46c0554adec8bb221fd9e2cb531a6bce5e0386d012ce5c754e573739c`. The builder, scorer and replay tools check the version name and a pinned SHA-256 fingerprint of the artifact checksums. A build with identical data can record a different builder commit. Candidate output is published after scoring succeeds. Repeating an identical run reuses its output directory. Choose a new directory for different results.

1. Read `train.csv.gz` for fitting. Read the snapshots named in `eval.csv.gz` to make predictions. The `rain` column is the verification label and belongs only in training and scoring.
2. Write a CSV or gzipped CSV with the header `issue_utc,lead_min,p_rain`. Copy each eval timestamp and lead exactly once. Use probabilities from zero through one.
3. From the checkout root, run the scorer.

```sh
python3 research/coast-benchmark/score.py --version v1-preview --candidate predictions.csv.gz
```

The scorer finds the dataset under `.radar-week/coast-benchmark/v1-preview`. Use `--data` to specify another parent directory. To check the installation, submit `.radar-week/coast-benchmark/v1-preview/incumbent.csv.gz`. An incumbent self-comparison returns **NOT BETTER**.

## Input contract

Each UTC forecast has one gzipped JSON snapshot shared by all three leads. Paths inside it are relative to the dataset directory. The snapshot contains the following observations.

| Input | Representation |
|---|---|
| Radar | Four PNGs in observation order, at issue minus 25, 20, 15 and 10 minutes. The accompanying projection gives growth, live extrapolation and the maximum over a 5×5 area for each lead. |
| Coast gauge | Sixty one-minute rain amounts in mm, ending 20 minutes before issue. The separate minute series supports the longer station histories. |
| Five official stations | Native IMS records through issue minus 30 minutes. Date-for-sort uses the source's fixed UTC+02 clock. Each station also has four rain rates in mm/h covering its native interval, 30, 60 and 120 minutes. |
| Airport | Observed Ben Gurion relative humidity (%), visibility (statute miles), wind speed (knots) and rain indicator. The indicator requires a decoded weather code or an observed CAVOK report. |
| Upper air | Bet Dagan relative humidity (%) and wind speed (m/s) near 850 hPa, with the nominal launch timestamp. |
| Infrared | Two timestamp-verified PNGs, older first. Coast brightness is the normalized displayed intensity. Trend is current minus previous brightness. |
| GFS | For each lead, onshore then offshore precipitation (mm), relative humidity (%), wind speed (km/h), CAPE (J/kg) and low cloud (%). Both use previous-day forecast information. Low cloud comes from native NOAA 0.25° data, using the latest nominal cycle at least 24 hours before the target hour. |

A label is one when any Coast gauge minute from target −4 through +5 has measured rain. Every minute in every label window must exist. The source archive supplies historical reporting delays. Actual receipt times are available only for live captures.

## Coverage and reproducibility

| Split | UTC dates | Forecast times | Rainy dates | Confirmed dry | Unknown | Wet verification windows |
|---|---:|---:|---:|---:|---:|---:|
| Train | 118 | 1,333 | 34 | 46 | 38 | 191 / 3,999 (4.8%) |
| Eval | 9 | 561 | 7 | 2 | 0 | 528 / 1,683 (31.4%) |

The incumbent scores 0.133715964224. Train spans October 14, 2024 through February 1, 2026, with gaps. Eval spans November 26 through December 6, 2026, with four autumn dates and five winter dates. The verified archive supplies no spring or summer eval dates.

The split uses earlier data for train and later data for eval. It keeps each issue and its three leads together. All evaluation inputs and targets must clear the boundary. A verified dry day separates the weather systems in the two splits. Evaluation accepts an eligible forecast on the five-minute capture schedule, the documented hourly calendar, or the fixed seasonal probes. Rain-triggered acquisition alone cannot qualify an evaluation issue.

The manifest records dates by month and season, rainy and confirmed-dry days, wet verification windows, distinct observed storms, exclusions, model identity and checksums. A date is confirmed dry only when all 1,440 UTC gauge readings are present. Missing readings interrupt storm episodes. Six hours of dry readings separate episodes. Several late-2026 storms informed earlier model choices. Treat this as a retrospective comparison on the available dates. Year-round coverage remains provisional.

Build from the saved source archives with the following command. The output includes the images and measurements needed to use the dataset offline. Rebuilding into an existing version checks every artifact hash.

```sh
uv run --locked python research/coast-benchmark/build.py \
  --coverage "$COVERAGE_ARCHIVE" --raw "$RADAR_ARCHIVE_CHECKOUT" \
  --cache "$COAST_COMBINATIONS_CACHE" --station-cache "$GAUGE_FUSION_CACHE/47"
uv run --locked python -m unittest discover -s research/coast-benchmark
```

## Previous experiments

The December 13 replay compares six frozen candidates against the full-strength Phase 51 champion. It uses all 1,683 eval keys and checks each reconstructed champion probability against the frozen file. The candidates retain their original fits. Some of these weather systems informed earlier model choices.

| Frozen model | Equal-lead Brier |
|---|---:|
| Phase 51 full strength (champion) | 0.133716 |
| Phase 51 half strength | 0.135325 |
| Phase 52 weather-regime selector | 0.136354 |
| Phase 49 learned eight-group blend | 0.137407 |
| Phase 47 station correction | 0.142534 |
| Phase 49 fixed 75/25 blend | 0.143440 |
| Phase 43 radar and gauge reference | 0.151767 |

All six candidates scored **NOT BETTER**. [Full-precision scores and prediction hashes](frozen-scores.json). Use the command below to regenerate their prediction files and the full-precision results in `.radar-week/coast-benchmark/comparisons/v1-preview/previous-experiments/`.

```sh
uv run --locked python research/coast-benchmark/previous_experiments.py
```

## Retraining on v1-preview

The frozen full-strength Phase 51 champion scored **0.133716**. All seven refitted variants scored **NOT BETTER** on the same 1,683 rows. Phase 52 came closest, with 1.00% higher Brier error. All comparisons use the original model decision rules and the same 15-, 30- and 60-minute weights. [Full-precision scores, training counts and artifact hashes](retrained-scores.json).

| Model | Archived fit | Retrained |
|---|---:|---:|
| Phase 52 weather-regime selector | 0.136354 | 0.135057 |
| Phase 51 half strength | 0.135325 | 0.135564 |
| Phase 49 fixed blend | 0.143440 | 0.136319 |
| Phase 51 full strength | 0.133716 | 0.136620 |
| Phase 47 station correction | 0.142534 | 0.137694 |
| Phase 49 learned blend | 0.137407 | 0.139930 |
| Phase 43 radar and gauge | 0.151767 | 0.145956 |

The base refit used 3,999 rows from 118 training dates. The ten-minute Coast gauge peak supplied the intensity class for each Phase 43 target. Its wet/dry classification agreed with every benchmark training label. The training timestamps also supplied the official donor-station targets and 8,683 matched station/radar outcomes for the eight Phase 49 expert groups. The fitting code used the station and radar archives only for training targets at those timestamps. Earlier stages kept their historical station-packet inputs. Phase 51 added the airport, upper-air, infrared and GFS inputs.

Each month of training predictions came from fits using only labels verified at least 24 hours before its first issue. The final corrections used active cases with those earlier predictions available, giving 510 rows for Phase 47, 470 for the Phase 49 learned blend, and 327 for Phase 51. Both Phase 51 strengths shared the refitted coefficients. Phase 52 and the Phase 49 fixed blend retained their original decision rules and used refitted components. The station-masking draw used a stable seed per issue and site. Phase 43 used a 5,000-iteration ceiling to reach its original optimizer tolerances on the new training folds.

From this checkout, use the same Phase 47 station and radar archive as the original experiment.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --locked --with scikit-learn==1.7.2 \
  python research/coast-benchmark/retrain.py --station-radar-archive "$PHASE47_CACHE/panel.npz"
```

The run writes the fitted models, candidate prediction files and full-precision results to `.radar-week/coast-benchmark/comparisons/v1-preview/retrained/`. The weights are saved before the evaluation snapshots are loaded.
