# Coast radar and gauge panel

Run `uv run --locked python research/46-multisource/base.py` from the repository root. The command reads the phase 32 archived radar and gauge pairs and the original four-scan radar imagery. It writes the matched table to the system temporary directory. The optional `--only-core` flag skips raw image extraction for experiments using the already archived radar/gauge columns. The same command can resume interrupted raw image processing from completed chunks in the cache directory.

## Forecast clock

Every issue uses the four radar images at issue −25, −20, −15 and −10 minutes. The direct Coast gauge history ends 20 minutes before issue. All extra local gauge statistics use only preceding minutes. Missing observations produce missing statistics. Replay enforces these nominal delays; it cannot establish when each archived input first became available online.

The target is the five-class peak across all ten one-minute readings from target −4 through +5. Incomplete target windows are excluded. `prev_y` uses the same window shifted five minutes earlier for scoring shower transitions. Neither target is an input. The `storm` array identifies a measured wet episode intersecting a target window; zero indicates no measured wet minute in that window. Cluster active dry cases as well as wet cases when estimating uncertainty for the complete primary score.

## Training and verification

The pre-2025 records are available to fit the initial reference. Training rows for the downstream learners start in January 2025. Each lead's nonlinear and radar–gauge models are refit using only earlier calendar blocks. A seven-day embargo separates labels used to fit the reference from each new prediction block. The scoreable blocks start on January 1, February 1, March 1, April 1, November 1 and December 1 of 2025 and end before December 29. Entire issue and gauge verification windows lie within each block. For February 2026 selection and November 23–December 6, 2026 confirmation, the predictions use the archived frozen phase 43 parameters. The frozen phase 44 strength-only comparator is available exclusively on those two evaluation calendars.

The resulting phase 43 reference on the confirmation panel reproduces the earlier active RPS at +15 (0.066317), +30 (0.072502), and +60 (0.083947). There are 86,636 training rows, 19,134 selection rows, and 10,623 confirmation rows across the three leads before source availability filtering. Three forecasts of one verifying timestamp represent three lead-specific forecasts; they do not represent three independent storms.

## Additional predictors

The local gauge supplies the peak and count of wet minutes in the last 5, 15 and 30 measured minutes. Two interactions multiply the last five-minute peak by radar growth and by the difference between raw coverage and growth-adjusted coverage. The existing gauge recency and 15/60-minute totals remain in the comparator.

The radar predictors include the frozen projected rank, previous projected echo coverage, and the difference between current and previous projected coverage. For an intensity history, take the terminal flow vector of the existing curved backtrajectory and use it to trace a straight local path from Coast to each of the four images. Measure the mean ordinal echo strength over a 3 × 3 pixel patch on each image. Calculate oldest-to-newest change and maximum patch strength. If the path leaves the available image, the affected values are unknown. This is an approximation to along-path evolution and is not a rain-rate measurement. Historical overlap is checked by comparing continuous growth, echo coverage and nearby growth with the original archived core features.

`motion_x` and `motion_y` are eastward and southward pixels per five-minute scan. `motion_east_ms` and `motion_north_ms` are eastward and northward metres per second, converted using the radar image georeference at Coast latitude. Different forecast leads can trace to different upstream wind fields at the same issue time.

## Coverage before joining additional sources

| Calendar | Unique issues | Wet gauge storms | Dry | Very light | Light | Moderate | Heavy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Expanding training | 29,242 | 51 | 83,290 | 2,406 | 387 | 403 | 150 |
| Selection | 6,382 | 6 | 18,873 | 231 | 15 | 15 | 0 |
| Confirmation | 3,545 | 5 | 9,393 | 780 | 135 | 213 | 102 |

Class counts span all three forecast leads. February contains no heavy verifying observation, so this panel cannot establish a change in heavy-rain recall across calendars.

Full-resolution replay recovered projected echo rank and velocity for every included training, selection and confirmation row. A complete four-frame straight-path rank history remained within the supported image for 86,464 of 86,636 training rows, 18,968 of 19,134 selection rows and 10,598 of 10,623 confirmation rows. The phase 44 strength-only comparator yielded active five-minute-clock RPS of 0.014930 / 0.015082 / 0.017137 on selection and 0.063756 / 0.072175 / 0.084017 on confirmation at +15 / +30 / +60.
