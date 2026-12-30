# Tel Aviv Coast model comparison

Use [v3-peak3](DECISIONS.md) for all unified forecast decisions. The [migration replay](REPLAY.md) compares v7 and five alternatives. Read the [Coast dataset](../coast-history/README.md) for all current evaluations. The procedures below reproduce the historical binary results. Keep gauge outcomes separate from prediction inputs.

## Historical binary reproduction

Use `v2-centered` to compare binary rain probabilities at 15, 30 and 60 minutes. Each model gets the same input snapshots. The comparison reports one Brier score per model, averaged equally over the three leads. A strictly lower score earns **BETTER**. The verdict applies to the recovered weather in this version.

The v2 verdict describes only binary skill. Archived studies use `binary_replay.py` to reconstruct their original reports.

## Reconstruct the historical inputs

The historical five-minute label version is `v2-centered`. To build it from a verified `v1-preview` archive, run `uv run --locked python research/coast-benchmark/relabel.py`. The command preserves the original files, verifies every input checksum, and regenerates training and evaluation labels from the gauge archive. The scorer rejects old versions, unknown target IDs and changed files. Each verdict is evidence for user review. Only the user can approve a champion update or evaluation change.

1. Read `train.csv.gz` for fitting. Read the snapshots named in `eval.csv.gz` to make predictions. The `rain` column is the verification label and belongs only in training and scoring.
2. Write a CSV or gzipped CSV with the header `issue_utc,lead_min,p_rain`. Copy each eval timestamp and lead exactly once. Use probabilities from zero through one.
3. From the checkout root, run the scorer.

```sh
python3 research/coast-benchmark/score.py --version v2-centered --candidate predictions.csv.gz
```

The scorer finds the dataset under `.radar-week/coast-benchmark/v2-centered`. Use `--data` to specify another parent directory. To check the installation, submit `.radar-week/coast-benchmark/v2-centered/incumbent.csv.gz`. An incumbent self-comparison returns **NOT BETTER**.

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

A label is one when any Coast gauge minute from target −2 through +2 has measured rain. Every minute in every label window must exist. The source archive supplies historical reporting delays. Actual receipt times are available only for live captures.

## Coverage and reproducibility

| Split | UTC dates | Forecast times | Rainy dates | Confirmed dry | Unknown | Wet verification windows |
|---|---:|---:|---:|---:|---:|---:|
| Train | 118 | 1,333 | 34 | 46 | 38 | 144 / 3,999 (3.6%) |
| Eval | 9 | 561 | 7 | 2 | 0 | 436 / 1,683 (25.9%) |

The incumbent scores 0.121990911872. Train spans October 14, 2024 through February 1, 2026, with gaps. Eval spans November 26 through December 6, 2026, with four autumn dates and five winter dates. The verified archive supplies no spring or summer eval dates.

The historical training period precedes evaluation. It keeps each issue and its three leads together. All evaluation inputs and targets must clear the boundary. A verified dry day separates the weather systems in the two splits. Evaluation accepts an eligible forecast on the five-minute capture schedule, the documented hourly calendar, or the fixed seasonal probes. Rain-triggered acquisition alone cannot qualify an evaluation issue.

The manifest records dates by month and season, rainy and confirmed-dry days, wet verification windows, distinct observed storms, exclusions, model identity and checksums. A date is confirmed dry only when all 1,440 UTC gauge readings are present. Missing readings interrupt storm episodes. Six hours of dry readings separate episodes. Several late-2026 storms informed earlier model choices. Treat this as a retrospective comparison on the available dates. Year-round coverage remains provisional.

Build from the saved source archives with the following command. The output includes the images and measurements needed to use the dataset offline. Rebuilding into an existing version checks every artifact hash.

```sh
uv run --locked python research/coast-benchmark/build.py \
  --coverage "$COVERAGE_ARCHIVE" --raw "$RADAR_ARCHIVE_CHECKOUT" \
  --cache "$COAST_COMBINATIONS_CACHE" --station-cache "$GAUGE_FUSION_CACHE/47"
uv run --locked python -m unittest discover -s research/coast-benchmark
```

## Five-minute champion comparison

All candidates lost to the incumbent on the same 1,683 rows. Lower equal-lead Brier is better. The original candidate fits retain their previous training targets. Refits use five-minute Coast totals. Auxiliary station features retain their native cadence.

| Model | Original fit | Refit |
|---|---:|---:|
| Phase 51 full strength | 0.121991 | 0.126132 |
| Phase 51 half strength | 0.122545 | 0.124234 |
| Phase 52 regime | 0.122592 | 0.128012 |
| Phase 49 learned | 0.123573 | 0.131226 |
| Phase 49 fixed | 0.124976 | 0.128379 |
| Phase 47 correction | 0.126010 | 0.131158 |
| Phase 43 reference | 0.131017 | 0.138883 |

Reproduce the [original](original-scores.json) and [refitted](retrained-scores.json) results from the verified dataset and original station archive.

```sh
uv run --locked python research/coast-benchmark/previous_experiments.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --locked --with scikit-learn==1.7.2 \
  python research/coast-benchmark/retrain.py --station-radar-archive "$PHASE47_CACHE/panel.npz"
```
