# One champion for the phone

The phone needs one forecast for the requested point. The former API read two independent snapshots. The phone rendered only the regional one. The station has no Now or intensity model and lies about 3.2 km from the guest default. Use one location-aware predictor that accepts expert outputs internally. An HTTP request must never select a model.

## Regional release

The `coast84_motion25` champion uses `station_grid_coast84` and the [Phase 69 grid](../research/69-regional-release/README.md). Use a neural blend at +15 and conditional occurrence at +30. Keep Phase 59 Now. Use the [Phase 70 neural model](../research/70-dual-hour/README.md) at +60. For matched Coast use motion at +15 and blend five class masses with 43.07% Phase 64 radar at +30 and 28.90% neural radar at +60. At the matched station, blend each fused future rain probability with 25% motion before interpolating. Keep the wet class mix. The private grid carries the Phase 64 +30 input and three anchor motion values in `coast_motion`.

The [Phase 74 timeline](../research/74-timeline/README.md) averages motion probability with time interpolation between the final anchors. Keep raw motion matrices inside the private grid. The compiler validates and replaces them with nine blended matrices keyed by lead before publication. A missing or invalid matrix fails the issue. Preserve the previous valid forecast until its normal expiry.

The Worker reads and writes `champion-coast84`. The previous key belongs to the previous Worker. Seed the new key before switching versions. Keep the stable private source product `grid` for monitoring. Its receipt records `regional-grid-coast84`. If a saved grid belongs to a previous model, the writer must never relabel that issue. Use a newer issue for migration.

Browser forecast requests must send `X-Rain-Scale: peak3-v2` from the updated legend script. A tab with the old model-specific legend receives HTTP 409 with a reload prompt. Apply this check to public, owner and direct browser requests. The private bridge and non-browser probes can still request the versioned forecast without browser headers.

## Quarter-weight intensity

The Coast motion champion retains [Phase 82](../research/82-quarter/README.md) conditional intensity. Require the matching Coast motion policy. Reuse existing grid projections with no new network requests. Mark the private input revision `regional-grid-coast84` and require two conditional distributions in `station_rate`. Reject stale grids from a different revision. Preserve the last valid snapshot until normal expiry on failure.

Translate all anchors to peak-rate classes after station fusion. Apply the spatial result only for matched Coast at +15 and +30. Strip the private fields. Keep eyewitness tags and old replays on their original scales. Stage a new issue, separate receipts, matching readers and Worker key `champion-coast84` together. Retain the old key and files for rollback. Use the [refitted policy and native benchmark](../research/84-dec29/RELEASE.md).

## Implementation plan

Follow the rows in order. Each row depends on the preceding contract. Complexity uses a 1–10 scale.

| Step | Complexity | Input and change | Done when |
|---|---:|---|---|
| 1 | 2 | Pin one identity, implementation and component revisions in new serving/champion.json. Amend AGENTS.md. | Unknown, multiple and incompatible selections fail before publication. |
| 2 | 5 | In new serving/predictor.py implement ChampionPredictor.predict(grid, coast, now) and the configured station and grid ensemble. | serving/test_predictor.py checks issue matching, pixel boundaries, stale observations, malformed input, intensity and missing Coast. |
| 3 | 4 | Change serving/public/publish.py and publish.cron to compile a single immutable champion.json locally and send its public projection under one key. | serving/public/test_publish.py checks retry, idempotence, ordering, redaction and no partial writes. |
| 4 | 3 | Point serving/mobile.cron at the new file. Archive the result alongside internal inputs in serving/record_live.py. | serving/test_record_live.py checks a captured issue never changes. |
| 5 | 5 | Read one snapshot in serving/mobile.py. Preserve v1 and v2 shapes and derive the station view. | serving/test_mobile.py and research/49-coast-combinations/test_live_client.py exercise clocks, mixed versions and archived radar and simulated station packets. |
| 6 | 5 | Replace both publish routes and KV reads in serving/public/worker.ts with one authenticated write and one location lookup. | serving/public/worker.test.ts checks same issue, parity, expiry, unavailable station and errors. |
| 7 | 4 | Reproduce both baselines and run research/unified/PLAN.md plus Now and spatial checks. Update .github/workflows/verify.yml, README.md, serving/README.md, RESEARCH_ROADMAP.md and experiments_log/DECISIONS.md. | Replay counts and report reproduce. Regressions and unsupported capabilities appear in the decision. |

The shared page continues to render the v2 grid field. Research scripts, input collection, historic model artifacts and the loopback expert used by the Coast job keep their existing inputs. The grid and Coast jobs write private intermediate files. Neither file is a publication endpoint.

## Extension contract

A replacement must implement the abstract predictor in serving/predictor.py and register its implementation key with the factory. The release selects exactly one implementation and model ID. The following shows the call at the serving boundary.

```python
predictor = load_predictor()
snapshot = predictor.predict(grid, coast, now)
validate_snapshot(snapshot)
```

Return four lead fields (0, 15, 30, 60 minutes), each with one wet probability per cell and four conditional wet shares, either shared or per cell. For each cell the five probabilities are dry 1−p and p times the four wet shares. Pin the geometry and issue. Keep decision thresholds separate from probabilities. New predictors need the same contract tests, an offline replay, release-specific cutoffs, a distinct ID and explicit approval. Never load arbitrary code from a client or snapshot.

## Delivery and acceptance

- Compute once per issue on the Jetson. Keep network acquisition in the existing rate-limited collectors. The request path performs a cached lookup, with no new provider requests. The compiler operates on 3,844 cells, four anchors and nine intermediate horizons. Serialize local updates under a lock and replace the file atomically. Retry an unacknowledged upload. Never revise an issued forecast or mix issue times.
- Wait up to the first two minutes of a slot for the matching Coast expert. The explicit Phase 49 auxiliary-cache-missing packet counts as unavailable after validation. In the final minute poll the local file up to six more times at nine-second intervals, ending by second 294 under normal scheduler timing. A late arrival can still miss the deadline. If still missing, publish the regional forecast with no station attribution. Never substitute a previous station reading. Reject malformed components, preserve the last valid file and report failure. Enforce the five-minute build deadline. Mark a result delayed after six minutes and suppress alerts. Expire the station view and fused cell at fifteen minutes and other cells at thirty.
- Before activation run the checks in .github/workflows/verify.yml, replay the registered evaluation, and review the exact PR commits. A strict all-metrics win requires improvement versus both relevant baselines per horizon, including Now, calibration, classification and intensity, with independent station evidence for spatial claims. Report ties, missing evidence and regressions. Use the [normalized RPS ranking](../research/coast-benchmark/DECISIONS.md) for promotion. Keep boundary Brier scores diagnostic. No release or evaluation policy change without explicit approval.
- Preserve old release files, scheduler, Worker version and KV keys. Before switching readers, build and validate the new file in an isolated release directory. Seed the new KV key with its public projection using the deployment binding. Switch the Worker, publisher, private server and capture together. Check signed-out and owner views at Coast and another point, including threshold equality, status, timestamps and a subsequent scheduled issue. Compare the digest of the archived snapshot’s public projection with the uploaded body digest. If any fail, restore the prior release, cron, readers, publisher and Worker together. Restart the previous writers and verify the next issue. Do not combine configurations across releases.

## Capability checks

The release supports these capabilities across its internal experts. A check indicates an implemented path, not an improvement at every location. A request for the default Tel Aviv point stays on the local radar forecast. Station inputs currently influence only the Coast cell and only future leads with a matched expert. Availability depends on receipt times and quality checks.

| Capability | Path | Evidence |
|---|---|---|
| Radar | ✅ IMS input | serving/test_grid.py |
| Motion projection | ✅ Per lead | serving/test_grid.py |
| Recent Coast gauge | ✅ Station expert | research/49-coast-combinations/test_live_client.py |
| Kfar Hayarok | ✅ When timely | research/49-coast-combinations/test_live_client.py |
| Other weather stations | ✅ Station expert | research/49-coast-combinations/test_live_client.py |
| GFS | ✅ Phase 51 | research/coast-transfer/FLOW.md |
| METAR | ✅ Phase 51 | research/coast-transfer/FLOW.md |
| Learned multisource ensemble | ✅ Coast blend | serving/test_coast_binary.py |
| Motion-dependent averaging | ✅ Station expert with receipt checks | research/coast-transfer/test_production.py |
| Current rain | ✅ Smoothed Phase 59 | research/unified/NOW.md |
| Intensity | ✅ Five probabilities per lead | research/unified/RESULTS.md |
| GPS | ✅ Inside the regional grid | serving/test_mobile.py |
| Calibrated rain decisions | ✅ Inclusive per-lead and expert cutoffs | serving/public/asset_routing_test.py |

A station-only forecast cannot replace a missing grid. This reduces station availability in grid outages. The independent publication paths previously kept a station forecast available. Compare issue coverage and match delays before approving activation. A matched-issue replay tests probabilities conditional on availability. It cannot estimate the share that would meet the new compilation deadline.

## Changing revisions and recovering state

The compiler rejects any existing snapshot from another release. It also rejects corrupt state. Never point a new compiler at the prior release's live file. Stop the scheduled publisher under its lock, preserve the last file and receipt outside the data directory and prepare a new staging directory on the same filesystem. Copy only the new issue's two inputs into staging. Run `build(staging, int(time.time()))` from serving/public/publish.py. Require the new issue to be strictly newer than the saved receipt and pass `validate_snapshot`. Atomically replace data/champion.json with the staged file and move the old champion.receipt aside before enabling the new writer. Keep the lock until the file, readers and public key agree. Let the first authenticated upload write a fresh receipt. On failure restore the previous release and its matching file, receipt and KV value together. For corrupt state retain the rejected bytes privately for inspection and repeat the procedure using a newer issue of the approved release.
