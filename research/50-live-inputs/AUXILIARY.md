# Prospective Coast forecast with auxiliary weather inputs

This shadow study asks whether airport reports, infrared imagery, day-ahead GFS or Bet Dagan soundings improve the actual production Coast forecast after calibration. Each arm predicts the same ten-minute binary gauge outcome at 15, 30 and 60 minutes. The public forecast continues to use its deployed champion.

## What the Jetson records

On every minute tick, consider only the current five-minute issue. Wait for the capture of the production Coast probabilities for that exact issue. The production capture and the completed input read must both precede the next five-minute boundary. That deadline precedes the earliest verification window by another five minutes. The Jetson stores the issue, original probabilities, exact production capture time, input read start and finish, feature vectors and contributing observation timestamps, receipt timestamps and revision IDs. A retry returns the original packet. A missed slot stays missing. No process fills an elapsed forecast with later measurements.

The external data cutoff is the nominal issue, including when the operational champion becomes available a few minutes later. The publisher saves a separate immutable prediction packet with the model digest, feature packet digest, probabilities and publication time. It reads no outcomes during this process. During the 14-day enrollment period it saves the input and champion packets before a fitted model exists.

| Group | Inputs and cutoff |
|---|---|
| Ben Gurion METAR/SPECI | Latest LLBG report observed at least 20 minutes before issue, up to 100 minutes older than that delayed clock. Relative humidity, visibility, wind speed and reported precipitation code. |
| Meteosat infrared | Mean brightness in the trained 3×3 Coast neighborhood of the exact eligible 10.5 µm half-hour tile. The latest tile is at least 30 minutes old. A trend requires that tile and its predecessor exactly 30 minutes earlier. Tile digests are checked. A substituted or missing frame cannot supply a trend. |
| Previous-day GFS | Each lead reads its own UTC target hour. Retain the day-one forecast for the onshore and offshore points. Include precipitation, relative humidity, wind, CAPE and low cloud. A missing field stays unknown. |
| Bet Dagan upper-air profile | Newest nominal launch at least 210 minutes old and at most 22 hours old. Read humidity and wind speed at the closest reported level within 10 hPa of 850 hPa. |

## Frozen model and enrollment

Use the same enrollment timestamp and fixed 14-day training window as the municipal study. The first UTC midnight at least 24 hours after the cutoff starts confirmation. A delayed fit can issue only at subsequent slots after the model exists. The score denominator includes missed confirmation slots. Freeze one artifact for the entire run. Training uses only timely input packets with Coast outcomes finalized by the cutoff. Verification uses the municipal study’s centered ten-minute interval and fixed 24–48 hour label-finalization rule.

The benchmark is the untouched production probability. For each lead train six adjustments on *exactly the same examples*: one calibration using only the champion, one using all four auxiliary groups, and four each leaving out one group during both training and inference. The champion log-odds, clipped at probabilities 0.00001 and 0.99999, supply the fixed offset. The calibration has an intercept and a correction to the champion slope. Each included feature supplies a bounded numeric term and an availability indicator. A missing field contributes zero to the numeric term. Use a summed logistic loss with an L2 penalty of 8 on every fitted coefficient, fixed before seeing confirmation outcomes. Each lead requires at least 20 wet cases, 20 dry cases and three distinct UTC issue days with wet targets. Smaller samples produce explicit abstentions. If no source was observed during training, its fields supply no learned evidence even if it becomes available later.

## Run and report

Use the forecast release and its locked Python environment. For the on-device CPU, set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`. Use the same single-writer cron locks and persistent store as the municipal study. The two studies have distinct model files and issue archives.

```sh
r=research/50-live-inputs/auxiliary.py
cache=/data/sources
model=/data/receipt-shadow/auxiliary-v1.json
python "$r" --root "$cache" tick --model "$model"
python "$r" --root "$cache" daily-fit --model "$model" --start "$(cat /data/receipt-shadow/enrollment)"
```

Run `tick` once a minute from enrollment onward and `daily-fit` at 02:00 UTC every day. After fitting, run `score --model "$model" --start "$confirmation_start" --end "$end"` with aligned timestamps carrying UTC offsets. The report includes scheduled and issued forecasts, eligible operational baselines, label coverage, each source’s availability, per-lead Brier error and matched full-versus-comparator gains. Positive gain favors the full-input model. For every omitted source the report also compares only rows on which that source actually reported at least one field. Report its training support alongside that result. Resample paired issue days in 1,000 deterministic draws for the uncertainty interval once at least seven days are represented and three contain wet targets. A long dry spell or sparse feed leaves the study inconclusive. No result triggers promotion automatically.

### Full-schedule serving-policy score

The `served_policy` result for each lead and adjustment arm simulates using its timely saved shadow prediction when available. A missing shadow run or an immature fit uses the actual production Coast probability for the **same issue and lead** if its capture met the five-minute deadline. If both are unavailable, the slot is counted as unavailable. A production snapshot captured later is ineligible even if rain verification has not started. This policy describes a shadow comparison; the live phone can separately display an older, clearly dated forecast.

Every finalized labelled slot falls into exactly one count: `shadow_used`, `production_fallback`, or `unavailable`. Brier error and paired gain use the first two groups. `coverage_of_labelled` and the full scheduled, labelled and unavailable counts expose the cases without a score. An unlabelled slot has no verifiable outcome and stays in the scheduled denominator. Before scoring, the reader checks the model digest, issue identities, saved input digest, exact champion probability and capture/read/publication chronology against the immutable archives. Inconsistent records fail validation.
