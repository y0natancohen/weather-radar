# Radar replay and GPS predictor

## Reproduction

Set `DATA` to the local `v2-centered` directory that contains the frozen manifest. Run the first two commands from the repository root. After fitting the candidate into the same ignored directory, run the last command.

```sh
uv run --locked python -m unittest discover -s research/location
OPENBLAS_NUM_THREADS=1 uv run --locked python research/location/radar_gps.py "$DATA" .radar-week/gps/radar.npz
uv run --locked python research/location/location_predictor.py "$DATA" .radar-week/gps --issue 2026-12-03T18:35:00Z
```

Six workers verify the frozen manifest, split CSVs, packets and images. They check that each issue uses exactly the −25, −20, −15 and −10 minute scans. The archive establishes observation times. It cannot prove delivery by the deadline. Any exception aborts the job before replacing the previous file. The optical flow library reported singular matrices during outlier detection on this replay. All 1,894 issues returned finite features. A second run produced a byte-identical file.

## Data contract

`extract(frames, pixels)` consumes four decoded IMS images in chronological order and absolute integer pixel pairs in x, y order. The grid covers x 433–494 and y 428–489 inclusive. Use `serving/geometry.py` for the GPS conversion. A single projection supplies all requested cells. The code processes 25 × 25 neighborhoods in batches of 64 locations and reflects the grid at the edge.

The cache stores ascending issue seconds, absolute pixels, field names, the benchmark digest and three arrays. The axes are issue, site, lead, field. The leads are Now, +15, +30 and +60. The first three locations correspond to Coast, Bet Dagan and Kfar Hayarok. The other four are unlabeled probes.

- `X` has 16 fields. Growth, projected rank, persistence, latest local rank, change in local rank, speed, vector components, uncorrected coverage and neighborhood peak come from the issue scans. Isotropic kernels use widths of 1, 2.5, 4 and 7 pixels. Motion weighting adds uncertainty of half a five-minute step along the local velocity.
- `refit`, `refit_iso` and `refit_motion` in `X` use the Phase 59 Now and selected Phase 58 future fits. Keep these fields out of training and station holdouts. Earlier folds can overlap their fitted data.
- `probs` contains the five regional reference probabilities from dry through heavy. On the 561 Coast evaluation issues the regional Brier scores are 0.106228, 0.159027, 0.197451 and 0.222173. This reference excludes the station expert override.
- `motion` contains eastward and southward velocity in pixels per five minutes.

The replay checks the Coast projection, uncorrected coverage and peak against every archived future lead to absolute tolerance 0.000001. The fixture test checks the regional forecast against `grid.build_grid` at every cell, class and lead to absolute tolerance 1e−14.

## Research predictor

`LocationPredictor(model)` implements `ChampionPredictor` in the research environment. It checks the candidate ID, feature order, benchmark, target and threshold schema. Before calling `predict(grid, coast, now)`, prepare a mapping with `issue_time`, `published_at`, the verified `snapshot` and `frames` keyed by image name. Pass UTC seconds and use `None` for the unused Coast expert. The whole grid uses one learned fit with local weather and radar inputs. The research lookup requires matching geometry and model identity, applies inclusive per-lead cutoffs, omits decisions after six minutes and expires at thirty minutes. No production configuration selects this predictor.

A host timing check used every 28th issue starting at the first of 561 evaluation issues. Across 21 full grids the median for `gps_multisource_trajectory_v1` was 1.130 seconds and the 95th percentile was 1.418 seconds. Timing covers prediction and snapshot validation with preloaded inputs. Jetson latency, ingestion and upload remain unmeasured. Predictions at all seven points matched the cached point calculation within 1.12e−16 across all five classes. The smoke check also reads the three station coordinates by GPS.

For the December 3 issue above, rerunning the prediction reproduced all probabilities. Removing METAR, GFS or any single station's records in separate trials changed wet probabilities by more than 1e−10 at 3,844 cells for each horizon, except Hadera at +60 where 3,843 cells exceeded that tolerance. Adding 0.01 mm to each Coast minute did too. Station removal retained the separate Coast minute series. Removing METAR changed Now probabilities by up to 0.159 on this issue. Every training and evaluation packet carried METAR and GFS. Missing-source tests measure sensitivity outside that coverage. These interventions establish that inputs reach the predictor. They cannot establish accuracy away from labeled gauges.

## Joint replay

The [joint experiment](joint_replay.py) refits the selected forest on the earlier issues and supplies the matched Coast motion probabilities from the verified submission. The synthetic publication clock equals issue time. This verifies computation and identity under assumed availability. Actual receipt times remain unknown. The predictor rejects a missing, late, wrong-model or mismatched Coast expert. It uses a separate research identifier. Its reader omits the trajectory model's thresholds and decisions. The distance correction changes only occurrence. Where clipping produces zero rain probability, the conditional intensity shares still sum to one.

On the same 21 evaluation issues, the whole-grid joint model took a median 0.990 seconds and a 95th percentile 1.162 seconds with preloaded inputs on the development host. Maximum class error at the seven points was 1.12e−16 or less. Concurrent workloads varied across runs. These timings exclude expert preparation, network acquisition and publication. They cannot establish Jetson latency or compare model speed.
