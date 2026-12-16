# Five-minute rainfall at future leads

**Decision pending user approval.** Test +15 prospectively. Keep all served forecasts unchanged. The evidence at +30 and +60 does not clear the [prespecified uncertainty checks](PROTOCOL.md).

## Matched confirmation results

All four methods use the same 56 available Coast issue dates in late 2026. Compare the five-minute total centered on each target. Lower Brier and ranked probability scores are better. The two scores use the same design weights as Phase 57.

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

## Reproduction

Run `uv run --locked python research/58-future/replay.py`. The [results](results.json) contain the fitted coefficients, paired intervals and scores for every arm. Score pairs are Brier then normalized ranked probability score. The script writes only its research results.

The projection archive contains one row per unique Phase 57 issue minute. Use the Phase 32 image inventory at issue −25, −20, −15 and −10 minutes. At the Coast pixel extract combined coverage, echo rank and persistence from Phase 05 at steps 2, 5, 8 and 14. Both most recent frames clear gives zero inputs. The first three feature columns match Phase 57. Only complete gauge windows count. No phone tags or coordinates enter the archive.
