# Tel Aviv rain improvement plan

**Goal.** Reduce overall probability error on the forecasts people actually receive. Publish separate scorecards for the phone grid and the Coast specialist. Improve forecasts across ordinary dry days, storms, rain starts and shower endings. A candidate can lose individual cases. Rank it by its paired overall score and disclose the tradeoffs.

**First decision.** Repair input accounting and scheduled job error handling before training new models. Compare the fixed spatial correction, the +15 hybrid and the age-adjusted radar policy in parallel with Phase 51. Keep the verification window fixed. Compare each Coast candidate against the official Phase 51 reference. Retain the [regional Phase 59 model](../59-local/README.md) for Now. The [experiment matrix](EXPERIMENTS.md) defines 18 tests and compute budgets. The [repository approval rules](../../AGENTS.md) apply to every layer.

## Evidence and priorities

- The [official benchmark](../coast-benchmark/README.md) has 1,333 training issues but only 124 distinct wet target times. The 1,683 scored predictions share 188 distinct wet targets on nine issue dates. Four storm groups support the Coast transfer wet-case analysis. Report both forecasts and distinct targets. Repeated experiments on these dates cannot certify generalization.
- The benchmark's [snapshot builder](../coast-benchmark/sensor_archive.py) selects complete historical inputs with assumed availability. Operational delays need a second, receipt-timed replay. Never make an easier evaluation by dropping failures.
- The [Coast transfer study](../coast-transfer/README.md) found a 1.22% historical overall gain for the hybrid. At the historical cutoff above 50% it had four fewer detections and ten fewer false alarms. Its paired date interval includes zero. The fixed rule gained 0.63% and detected one extra wet case. The delayed-scan experiment recovered 285 more issues in one later storm period, with one additional miss. Use these as controls.
- The Kfar donor was empty on 1,070 of 1,112 earlier issues. A later check found 20 more empty packets. Simulating the gap did not hurt +15 on the frozen benchmark. Prioritize transparent missingness, then test age directly. Do not move a timestamp forward to imitate a newer reading.
- In 500 recent GFS revisions the only null field was low cloud. Its frozen weight is zero, as are the infrared and sounding weights. Test these fields by refitting and by masking. Changing the poll rate alone cannot activate them.
- A December 12–14 diagnostic joined airport revision IDs to archived Phase 51 packets. For missing rain codes with LLBG and CAVOK before trend or remarks, setting the rain indicator to zero changed 191 of 330 eligible predictions. Nine targets were wet. Pooled Brier on this slice rose from 0.015910 to 0.016031. Capture CAVOK separately. Keep the existing classifier input until a controlled refit beats it.

## Agent rotation and PR stack

Use one coordinator and three active workers at a time. Each gets an isolated checkout, an explicit file list and a read-only input manifest. The coordinator records which outcomes informed exploration. The verifier never trains the candidate under review. Review can proceed alongside work on the next layer. A rejected layer stays out of every descendant.

| Layer and branch under codex/ | Owner | Base and output | Acceptance before advancing |
|---|---|---|---|
| [A · weather-input-errors](https://github.com/y0natancohen/weather-radar/pull/39) | Reliability | main → collectors, scheduled jobs, private input diagnostics | Inject provider failures, malformed payloads, missing files, late observations and retries. Preserve the last usable snapshot, record each failure and prove the CLI exits nonzero. |
| B · weather-research-stack | Coordinator | A → Coast transfer scripts, aggregate results and this plan | Rebuild the panel and match Phase 51 and both spatial controls. Keep raw receipts and tiles private. |
| C · receipt-replay | Evidence | B → receipt manifest, replay and leakage tests, experiments 01–03 | Reproduce the archived published probabilities and all eligible issue keys. Distinguish direct acquisition from the source cache. |
| D1 · station-age | Stations | C → experiments 04–07 | Compare all-feeds, outage and strict station exclusion. Poison hidden station values and check predictions remain invariant. |
| D2 · radar-motion | Radar | C → experiments 08–11 | Validate spatial kernels on flat patches, translations, boundaries, failed motion and radar delays. |
| D3 · radar-learning | Models | C → experiments 12–16 | Pass the coverage, data-license, numerical and runtime pilots before scaling up. |
| E · coast-ensemble | Coordinator | C plus reviewed D winners → experiment 17 | Fit only to chronological out-of-fold probabilities. Show the marginal gain over every parent and a simple average. |
| F · decision replay | Operations and independent verifier | E → experiment 18 | Reproduce paired probabilities and model-specific F1 thresholds. Check receipt cutoffs, slot counts, latency, safe fallback, reproducibility and rollback. |
| G · coast-release | Release owner | F after approval → serving integration | Require explicit decision on evaluation or champion changes, independent exact-commit review, passing checks and deployment authorization. Verify a new public issue before retiring the previous release. |

Existing draft #36 targets a different base and reported merge conflicts at planning time. Audit its exported fields against the centered target before reusing code. Keep it separate from A. When a parent merges, retarget its child, reconcile the branch against the new parent and rerun the full diff review. Save both commit IDs, checks and verdict on each PR. Do not publish private directories, source packets, account details or provider credentials.

## Execution checklist

The following small work items name their inputs, output files and acceptance tests. Complexity runs from 1 to 6. Each row is a review unit. Long training and observation jobs run separately. Paths under C are relative to the proposed `research/61-receipt-replay/`. Paths under D and E are relative to `research/62-forecast-lab/`.

| Order · complexity | Action and files | Completion check |
|---|---|---|
| C1 · 3 | Use [the source store](../../serving/source_store.py) and [auxiliary revision query](../50-live-inputs/auxiliary.py) in new `manifest.py` to pin source, physical ID, observed time, valid time, receipt, revision and digest per forecast. | `test_manifest.py` rejects a later receipt, alias collision, checksum mismatch and invalid unit. Retain legitimate forecasts with future valid time issued earlier. |
| C2 · 4 | Join private production packets and source revisions in `replay.py`. Build one immutable row per product, site, issue, lead and candidate. | `test_replay.py` exercises duplicate input, changed revision, failed scan and a restarted batch. The same manifest produces the same hash. |
| C3 · 3 | Write `score_receipts.py` against [rain_target.py](../rain_target.py), preserving the existing UTC observation freeze. | `test_score_receipts.py` rejects incomplete windows, duplicate predictions and missing required keys. Count immature, unmatched and unavailable separately. |
| C4 · 4 | Freeze `splits.py` from whole storms and dry blocks. Use [earlier-only retraining](../coast-benchmark/retrain.py) as a reference. | `test_splits.py` checks all leads stay together, no crossing inputs or labels, and a held-out label change cannot alter training. |
| D1 · 4 | Create `stations/features.py` and `stations/run.py` using native ages, recent totals, missing intervals and source masks. Reuse [source-role controls](../48-source-roles/RESULTS.md). | `stations/test_features.py` checks age 30 vs 50, zero vs absent, aliases, surface and derived peer leakage. |
| D2 · 4 | Create `radar/project.py` and `radar/run.py` from the Coast transfer center, patch and velocity outputs. | `radar/test_project.py` checks target alignment, boundary sums, flat-patch neutrality, invalid pixels and true scan age. |
| D3a · 3 | Add `models/tabular.py` for pooled logistic and [histogram boosting](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html). | `models/test_tabular.py` checks held-out rows never enter calibration, stable seeds and missing-column behavior. |
| D3b · 5 | Add `models/crops.py` and `models/train.py` for the radar encoder pilot. Index crops once and mask missing radar targets. | `models/test_train.py` checks resume equivalence, valid-time splits, finite probabilities and retention of gauge-only cases. |
| D3c · 3 | Add `models/pilot.py` to record upstream code revision, data license, weights hash and expected units. | `models/test_pilot.py` rejects absent weights and mismatched units before training. Never label an initialized network as pretrained. |
| E1 · 4 | Create `blend.py` and `scorecard.py` to join candidate probabilities by keys and fit nonnegative weights with a sum of one. | `test_blend.py` rejects a missing parent or validation overlap, verifies a one-parent blend is identical, and reproduces the official scorer. |
| F1 · 4 | Use the [decision pipeline](../coast-benchmark/DECISIONS.md) with a forecast archive bound to the submitted probabilities. Keep raw source packets private. | Reject mismatched archive hashes and incomplete gauge windows. Rebuild the shared threshold table. Check reader parity and retry behavior. |

### Implementation contracts

For retrospective snapshots preserve the known timing assumptions. For receipt replay use the last **eligible** revision of each observation. Apply the receipt filter inside the revision selection.

```sql
SELECT id, observed, received, value FROM revision
WHERE id IN (
  SELECT MAX(id) FROM revision
  WHERE source = ? AND key = ? AND observed BETWEEN ? AND ? AND received <= ?
  GROUP BY observed
) ORDER BY observed
```

For model-training folds use a chronological gap of at least one day. For the F1 diagnostic retain the December 15 06:00 UTC split and preceding six-hour dry gap. Purge longer overlapping forecast vintages or training targets explicitly. Hold storms together across date boundaries. Freeze the issue list before applying model-specific availability.

```python
train = (last_label < validation_start - 86_400) & (storm_end < validation_start)
valid = (first_input >= validation_start) & (last_label < validation_end)
if set(storm_id[train]) & set(storm_id[valid]):
    raise ValueError("Storm crossed the split")
```

For each site, distinguish full evidence, a temporary observation outage and a permanently held-out station. The strict arm removes station IDs, co-located aliases, labels, history, surface readings, trained experts and derived features. The Coast minute instrument 299 and Coast station 178 share a site. Exclude map aliases 82 and 83. Never use a Coast-trained fallback for a strict unseen-Coast test. Native 10- or 15-minute totals can train separate heads. They cannot substitute for five-minute truth.

```python
steps = tuple((age_minutes + lead) // 5 for lead in (0, 15, 30, 60))
if age_minutes not in (10, 15, 20, 25):
    raise ValueError("Unsupported radar age")
if not np.isfinite(probabilities).all() or not ((0 <= probabilities) & (probabilities <= 1)).all():
    raise ValueError("Invalid forecast probability")
```

### Python and data review for every layer

- Start each new Python 3.12 module with postponed annotations. Use typed interfaces, module loggers and deferred log formatting. Keep the dependency-free export compatible with the installed ledger host. Prefer the project's existing unittest and uv setup. For new research datasets, validate types, clock units, site identity, field ranges, uniqueness, schema version and hashes at ingestion. Use strict Pydantic models in the research environment where available. Keep the runtime image independent.
- Split a missing observation from a failed acquisition. An eligible measured zero is evidence. An absent code is unknown. A late record is ineligible at the original issue time. A zero coefficient is a model choice. Check what the consumer used by following the revision from source to feature to archived issue.
- Use a domain exception with a safe reason and source or issue identifier. Chain the cause inside trusted boundaries. Sanitize URLs, response bodies and credentials before they reach logs. Expected temporary failures produce a persistent failed poll or skipped issue and a nonzero worker result. Surface all concurrent failures. Never catch a broad exception to continue or silently manufacture probabilities.
- For provider throttling use the shared cooldown, bounded retries and jitter. Preserve a good revision if an update is invalid. On partial output, store which rows passed, which failed and whether the job needs a retry. Unexpected failures propagate. Publish a forecast only through the existing atomic writer. A failed candidate must never overwrite the public incumbent.
- For each fix, write a regression case that fails on the parent and passes on the child. Use a temporary SQLite ledger and follow the real serialization path. Include malformed JSON, nulls, Boolean amounts, duplicate revisions, NaN, out-of-order receipts, full disk, deadline expiry, simultaneous failures, rate limits, recovery and replay after restart. Check the caller's exit status as well as the saved artifact. Test the public projection for private-field leakage.
- In the independent review, read every changed file and check the base and head hashes. Run the Python and data checks, inspect tests for weakened assertions and perturb a key condition such as `received <= issue`. The test must detect the altered behavior. Record results and outstanding limitations on the PR. Rerun the full review after any change.

### Open models and data budget

Start with the repo's existing motion and gauge implementations. Check the [pySTEPS stochastic ensemble](https://pysteps.readthedocs.io/en/stable/generated/pysteps.nowcasts.steps.forecast.html) only after reproducing the [Phase 56 numerical failures](../56-radar-ensembles/RESULTS.md). Compare a [CatBoost missing-value baseline](https://catboost.ai/docs/en/concepts/algorithm-missing-values-processing) under the same folds and search budget if boosting improves validation. A [DGMR implementation](https://github.com/openclimatefix/skillful_nowcasting) is a second checkpoint pilot after the smaller local encoder. Check licenses for code, weights and data separately. A coarse global forecast can contribute weather context only if its actual issue vintage and receipt are known.

Audit IMS gauges, radar, municipal feeds, permitted personal stations, airport, GFS, infrared and sounding first. Check INCA only when usable paired receipts exist. Consider fixed public camera views only with permission, time-stamped frames, daylight and lens-quality checks, and independent gauge agreement. Extract rain evidence without storing identifiable imagery. Keep observations from the phone or cameras as separate noisy evidence, never primary verification. Never use a report submitted after issue as an inference feature.

Cache immutable arrays by source hash, code SHA, model config, fold and seed. Every job expected to exceed ten minutes saves progress after each shard or epoch with atomic replacement. Record data, software and fit versions, validation decisions and failures in a local run manifest. Use an existing local MLflow or Prefect deployment if available, keeping experiment dependencies outside the serving image. On restart verify hashes before reusing any work. Stop an arm on nonfinite outputs or leaked labels. Do not retry schema errors in a tight loop. Honor provider cooldowns and disk reserves. No new paid compute or device changes are part of this plan.

## Decision and review

1. Run the following checks from the checkout. Supply the verified benchmark directory in DATASET. The Coast transfer commands require layer B.
```sh
uv sync --locked --python 3.12
uv run --locked python -m unittest discover -s serving
uv run --locked python -m unittest discover -s serving/public
uv run --locked python -m unittest discover -s research/49-coast-combinations -p test_live_client.py
uv run --locked python -m unittest discover -s research/50-live-inputs
uv run --locked --with scikit-learn==1.7.2 python -m unittest discover -s research/51-coast-aux-replay
uv run --locked python -m unittest discover -s research/coast-benchmark
OUT=$(mktemp -d)
uv run --locked python research/coast-transfer/panel59.py "$DATASET" "$OUT/panel.npz"
uv run --locked python research/coast-transfer/gridblur.py "$DATASET" "$OUT/panel.npz" "$OUT/hybrid.csv"
uv run --locked python research/coast-benchmark/score.py --data "$(dirname "$DATASET")" --version v2-centered --candidate "$OUT/hybrid.csv"
```
2. Keep the official score and benchmark files unchanged. Require identical keys, unchanged champion replay, clean error-path tests and a positive overall gain to open a model PR. Include baseline, parent and candidate side by side. Count all scheduled issues in the availability report. For missing candidate inputs, score the declared production fallback on eligible rows. Report base outages separately.
3. Use the best available archive. Rank by paired Brier alone and retain the incumbent on a tie or loss. Report storm and dry-day differences, uncertainty, calibration, missed starts, endings and p95 latency. Keep Now separate. Fit per-lead F1 thresholds on all eligible out-of-training predictions for the winner. Keep diagnostic holdout counts separate from refit counts.
4. After approval, publish the selected model, thresholds and matching readers in one release. Check Coast and grid independently. Compare the archived packet against the public product and check a new scheduled issue. Benchmark the five-minute deadline under load. On a model error, preserve the last valid snapshot, persist a reason and return a failing job status. Roll back by restoring the prior immutable release and schedule, then check a newer issue. Keep private inputs and credentials out of logs and Git.
