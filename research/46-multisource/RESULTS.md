# Multisource experiment results

Normalized five-class RPS on active-weather Coast gauge cases. Lower is better. Scores include the phase 43 fallback on eligible archive issues where a required source was unavailable. The columns for the two calendars weight the three leads equally.

| Configuration | February mean | Later mean | Later +15 | Later +30 | Later +60 |
|---|---:|---:|---:|---:|---:|
| Frozen specialist blend | 0.015568 | 0.074255 | 0.066317 | 0.072502 | 0.083947 |
| 1. Local gauge transitions | 0.015647 | 0.074385 | 0.066919 | 0.072962 | 0.083274 |
| 2a. Wind and donors | 0.015762 | 0.073438 | 0.065809 | 0.072081 | 0.082424 |
| 2b. Radar motion and donors | 0.015804 | 0.073735 | 0.066071 | 0.072433 | 0.082700 |
| 3a. Incoming radar path | 0.015683 | 0.074196 | 0.066169 | 0.072943 | 0.083475 |
| 3b. Incoming radar and wind disagreement | 0.015613 | 0.073745 | 0.065712 | 0.072501 | 0.083024 |
| 4a. Stationary IR | 0.016009 | 0.074630 | 0.067965 | 0.073568 | 0.082358 |
| 4b. Moving-path IR | 0.015949 | 0.074557 | 0.068124 | 0.073599 | 0.081947 |
| 5. Humidity and pressure | 0.015563 | 0.074013 | 0.066465 | 0.072562 | 0.083012 |
| 6a. All inputs, linear | 0.015568 | 0.072504 | 0.064221 | 0.071311 | 0.081982 |
| 6b. All inputs, boosted trees | 0.015491 | 0.072860 | 0.064761 | 0.071643 | 0.082175 |
| Frozen echo strength | 0.015716 | 0.073316 | 0.063756 | 0.072175 | 0.084017 |

## Frozen selection and later verification

The earlier development block chose the linear learner for the all-input comparison. The table shows the best eligible challenger per lead on February data, frozen before confirmation. The +30 challenger already lost to the finalist in February; that lead retained the reference.

| Lead | Selected | Later Δ RPS vs finalist (95% paired interval) | Later wet RPS, finalist → selected | Dry-case wet probability change, active / quiet | Storm blocks improved |
|---|---|---:|---:|---:|---:|
| +15 | 5_surface | +0.000147 (-0.000375, +0.000471) | 0.23568 → 0.23615 | +0.48 / -0.02 pp | 3/5 |
| +30 | 3_wind_path | -0.000001 (-0.001082, +0.000719) | 0.25955 → 0.25906 | +0.29 / -0.20 pp | 2/5 |
| +60 | 6_all_linear | -0.001965 (-0.005076, +0.000020) | 0.31703 → 0.30377 | +1.52 / -0.09 pp | 4/5 |

## What each source added

The differences below compare equally equipped learners at +15/+30/+60 on active timestamps with the required inputs. Negative favors the first model. The tree and linear learners both correct the same historical finalist. Source removal comparisons refer to the extra features above that finalist.

| Model compared with its control | February matched Δ RPS by lead | Later matched Δ RPS by lead | Later matched wet rows by lead |
|---|---:|---:|---:|
| 1_transition vs 1_core | -0.000069 / -0.000009 / -0.000038 | -0.000103 / -0.000119 / +0.000000 | 410 / 408 / 405 |
| 2_wind vs 2_donor | +0.000024 / -0.000085 / -0.000066 | -0.000274 / -0.000362 / -0.000284 | 410 / 408 / 405 |
| 2_radar vs 2_radar_control | +0.000001 / -0.000001 / -0.000001 | -0.000012 / -0.000010 / -0.000007 | 410 / 408 / 405 |
| 3_wind_path vs 3_path_control | +0.000066 / -0.000140 / -0.000136 | -0.000458 / -0.000442 / -0.000452 | 410 / 408 / 405 |
| 4_static vs 4_control | +0.000202 / +0.000126 / -0.000105 | +0.000465 / +0.000231 / +0.000239 | 400 / 400 / 400 |
| 4_moving vs 4_static_matched | -0.000049 / -0.000041 / -0.000062 | +0.000436 / +0.000365 / +0.000305 | 398 / 400 / 374 |
| 5_surface vs 5_humidity | +0.000043 / +0.000034 / +0.000028 | -0.000027 / +0.000066 / +0.000104 | 410 / 408 / 405 |
| 5_surface vs 5_pressure | -0.000126 / -0.000169 / -0.000167 | -0.000522 / -0.000560 / -0.000541 | 410 / 408 / 405 |
| 6_all_linear vs 6_core_linear | +0.000112 / -0.000156 / -0.000285 | -0.002790 / -0.001752 / -0.001485 | 410 / 408 / 405 |

The JSON outputs include onset, cessation, wet and dry errors, reliability bins, whole-storm/dry-day paired intervals, source coverage and the other source-removal controls. The archive has six wet storms in February and five later. February contains zero heavy-rain targets. Counts across leads and nearby timestamps share outcomes. Quiet-day rates refer to dates with no verified wet target in the sampled archive.

## Decision

Retain the official phone model and the existing peak-target finalist. The +60 linear model improved RPS on both historical calendars and four of the five later storms. It improved onset and ongoing rain but worsened cessation. At dry timestamps during active weather it raised the average wet probability by 1.52 percentage points, above the proposed one-point tolerance. Its paired RPS interval included zero. At +15 humidity and pressure lost on confirmation. At +30 the best eligible challenger already lost on selection.

Under the extra ten-minute delay on surface and infrared inputs, the same +60 fit scored 0.082108 RPS. The dry-active risk increase was 1.28 percentage points. Confidence intervals and the feature-removal analyses are exploratory across many comparisons.
