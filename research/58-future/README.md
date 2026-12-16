# Five-minute rainfall at future leads

**Research recommendation.** Test +15 prospectively before any promotion decision. Keep all served forecasts unchanged. The evidence at +30 and +60 does not clear the [prespecified uncertainty checks](PROTOCOL.md).

## Matched confirmation results

All methods use the same 56 available Coast issue dates in late 2026. Compare the five-minute total centered on each target. Lower Brier and ranked probability scores are better. The two scores use the same design weights as Phase 57.

| Lead | Rows | Wet | Selected inputs | Brier served → candidate | Ranked score served → candidate | Brier reduction |
|---|---:|---:|---|---:|---:|---:|
| +15 | 2,666 | 288 | Projected and local features | 0.04363 → 0.02524 | 0.02567 → 0.01888 | 42.2% |
| +30 | 2,666 | 274 | Projected coverage only | 0.04362 → 0.03525 | 0.02567 → 0.02235 | 19.2% |
| +60 | 2,669 | 268 | Projected and local features | 0.05836 → 0.05355 | 0.03230 → 0.03028 | 8.2% |

| Lead | Paired 95% Brier difference | Wet detection above 50% | Dry false alarms above 50% |
|---|---|---:|---:|
| +15 | −0.03293 to −0.00439 | 11.0% → 63.0% | 0.08% → 1.21% |
| +30 | −0.02042 to +0.00147 | 6.3% → 42.9% | 0.10% → 1.22% |
| +60 | −0.01087 to +0.00005 | 3.7% → 11.0% | 0.02% → 1.11% |

The +15 coverage-only refit scored 0.02756 Brier. Most of the gain over the deployed forecast comes from refitting for the five-minute target. Adding echo rank, persistence and current projected conditions improved that score to 0.02524. Coverage-only won +30 selection. A high current radar reading cannot justify assuming rain at every later lead.

The intervals resample issue dates, so storms spanning several days may reduce effective independence. These retrospective dates have appeared in previous research. Check newly received storms and dry breaks before considering promotion. The experiment concerns the phone grid at Coast. The separate binary Coast champion uses the full-input benchmark.

## Matched Phase 43 comparison

After selecting the candidates, I added the frozen Phase 43 specialist as a reference. The replay matches archived coverage at every issue and lead and uses an hour of gauge history ending 20 minutes before issue. It scores all methods on identical rows. Intervals below cover the candidate minus Phase 43 wet-case ranked score, resampling whole storms. Six hours without rain or a gauge gap separates storms.

| Lead | Phase 43 Brier | Phase 43 ranked score | Storms improved over Phase 43 | Paired 95% wet score difference |
|---|---:|---:|---:|---:|
| +15 | 0.02607 | 0.02198 | 4 of 6 | −0.0943 to −0.0416 |
| +30 | 0.03341 | 0.02336 | 5 of 7 | −0.0373 to −0.0184 |
| +60 | 0.05306 | 0.03105 | 5 of 6 | −0.0406 to −0.0154 |

Only +15 beat Phase 43 on both overall metrics. For +15 the active-weather ranked scores were 0.08194 served, 0.06972 Phase 43 and 0.06026 selected. Mean rain risk on active dry cases rose from 1.40% served to 6.81% selected. This exceeds the roadmap's proposed one-point dry-risk allowance. No lead qualifies for deployment. The JSON includes class counts, threshold scores, event differences, observed and forecast rain frequencies, transitions and dry-day slices.

## Reproduction

Run `uv run --locked python research/58-future/replay.py`. The [results](results.json) contain the fitted coefficients, paired intervals and scores for every arm. Score pairs are Brier then normalized ranked probability score. The script writes only its research results. With `--check` it verifies every refitted class probability to within 0.05 percentage points, then checks the published fit against all reported scores and choices without writing files.

The projection archive contains one row per unique Phase 57 issue minute. Use the Phase 32 image inventory at issue −25, −20, −15 and −10 minutes. At the Coast pixel extract combined coverage, echo rank and persistence from Phase 05 at steps 2, 5, 8 and 14. Both most recent frames clear gives zero inputs. The first three feature columns match Phase 57. Only complete gauge windows count. No phone tags or coordinates enter the archive.
