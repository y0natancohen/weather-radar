# Rain forecast release and research handoff

18 December 2026 · [Release rules](../../AGENTS.md) · [Decision ledger](../../experiments_log/DECISIONS.md) · [Original experiment plan](../68-transfer/PROMOTION.md)

**The phone runs v6. Keep v5 as the rollback release.** The +15 and +30 changes shipped together in v5 because they share inference and preserve the same matched station forecast. The +60 change shipped separately in v6 because it changes the matched forecast and had a smaller, exploratory gain.

The short-lead release kept Now and the hour unchanged. The hour release kept all shorter leads unchanged. Both kept the ten-minute scan lag, the standalone tracker and the pinned v2-centered reference. Use [the evidence](#what-the-evidence-says) for paired scores and [the research queue](#research-queue-for-the-next-agent) for the next experiments.

## Release evidence on 18 December 2026

Use the Git revisions below to reproduce each decision. Digest prefixes are the first 12 characters of SHA-256 over the file bytes in that tree. The regional model is `fd719fd748ba` throughout. The two candidates share the transition fit `d14039dda7ac`.

| Stage | Reviewed base → head | Champion / policy digest | Verification |
|---|---|---|---|
| Radar recovery | [#57](https://github.com/y0natancohen/weather-radar/pull/57) merged as `6f1ac6a` | `61fe3b10f64f` / `954eb9c781c5` | [Main CI](https://github.com/y0natancohen/weather-radar/actions/runs/50248897748) passed. Controller verified the 08:05 UTC issue. |
| Research | [#54](https://github.com/y0natancohen/weather-radar/pull/54) merged as `6e45020` | `61fe3b10f64f` / `954eb9c781c5` | [Main CI](https://github.com/y0natancohen/weather-radar/actions/runs/50255264947) passed. [Scheduled verification](https://github.com/y0natancohen/weather-radar/pull/54#issuecomment-7835477307) passed at 08:50 UTC on v4. |
| Short leads | [#55](https://github.com/y0natancohen/weather-radar/pull/55) `6e45020 → 81567df` | `e84b0ca02906` / `777d70ea1f55` | [Review](https://github.com/y0natancohen/weather-radar/pull/55#issuecomment-7834840581) and [CI](https://github.com/y0natancohen/weather-radar/actions/runs/50255861120) passed. [Merged v5](https://github.com/y0natancohen/weather-radar/pull/55#issuecomment-7836407082) at `e9b3761`. Verified 09:25 and scheduled 09:30 UTC. |
| Hour | [#56](https://github.com/y0natancohen/weather-radar/pull/56) `e9b3761 → a621ecf` | `c7c3a9ecfc57` / `6d5a776895c7` | [Review](https://github.com/y0natancohen/weather-radar/pull/56#issuecomment-7836502869) and [CI](https://github.com/y0natancohen/weather-radar/actions/runs/50267372417) passed. [Merged v6](https://github.com/y0natancohen/weather-radar/pull/56#issuecomment-7836861199) at `28bb5e9`. Verified 09:45 and scheduled 09:50 UTC. |

For v5 and v6 the signed-out browser showed four leads at both locations. The paired browser exposed tag status, location controls and historical replay. Each scheduled forecast matched its archive and upload receipt. The previous Worker key stayed intact. The approval covered both model and threshold decisions, the Verify workflow changes, the replacement +60 assertion and supplemental Linux mutation checks. The decision suites caught 14 of 14 targeted faults for v5 and 24 of 24 for v6. Offline exporters and diagnostics have numerical replays and incomplete mutation coverage.

The first #54 attempt rolled back after 15 minutes without a newer issue. The collector rejected the 08:15 UTC image and logged transport failures. The 08:25 through 08:40 issues all required that scan. The prior schedule, private reader and Worker matched their saved versions after rollback. The 08:45 issue used four newer scans. Its upload and archive matched. The retry verified 08:50 with the same v4 configuration. Check the scheduled inputs before attributing a publication timeout to a model. Never turn an unavailable scan into a dry prediction.

The refreshed [official submission](decision.json) scored .11845704662247826 on v2-centered. Its CSV digest remains `c40a858e25097b592444352ddfb18fe4fef176f80978935c3a56032f1284790e`. The receipt export digest is `d55fdf873801535f4a8415b7062dd1d384e60a549a93b29cde64b7b6fd77e588`. The only change to the decoded archive was the addition of 20 minute readings. These completed two windows at each short lead. The hour comparison and every earlier forecast stayed identical. Keep the private export identified by [the input digest](../69-regional-release/results.json) outside Git.

## What the evidence says

Brier measures probability error. Lower is better. The grid comparisons use the Coast point **before station fusion**. The matched comparison requires a same-issue station forecast. The historical release used 1,217 matched keys from one Coast history. It estimated the station weight on the v2-centered rows and fitted decisions on the eligible rows with confirmed receipts. The samples overlap. Do not add their counts or generalize the point results to every location.

| Forecast | Paired issues | Brier before → after | Earlier-cutoff F1 | Main trade-off |
|---|---:|---|---|---|
| Regional +15 | 3,555 | .025835 → .024724 | .7470 → .7380 | Weighted false alarms 108 → 118, misses held at 100 |
| Regional +30 | 3,555 | .032660 → .031788 | .5583 → .5508 | False alarms 433 → 306, misses 56 → 110, recall .8466 → .6986 |
| Regional +60 | 3,556 | .047292 → .046384 | .4020 → .4304 | Precision .3002 → .3785, recall .6079 → .4988 |
| Matched +60 with eligible radar receipts | 656 | .055004 → .054526 | .4176 → .4810 on 363 issues from December 15 at 06:00 UTC | Earlier-fit false alarms 104 → 80, two misses each. Full-refit F1 .5203 → .5082 with one extra miss |

- [Short leads](../69-regional-release/README.md) and [hour](README.md) lower equal-lead regional Brier from .035262 to .034601 to .034298. The +30 unweighted score worsened. On 889 confirmed receipts the short-lead scores worsened from .029526 to .030131 and .036354 to .037427. [Ranked probability score and ten-bin calibration error](../69-regional-release/diagnostics.json) improved at all three leads. All regional paired 95% Brier intervals include zero.
- The packaged Coast reference scores .121991. The earlier v4/v5 blend scores .118557 on the same 561 v2-centered issues from November 26 to December 6. The fixed-weight neural substitution scores .118462 and the refit .118457. These issues set the new weight. The release required a lower equal-lead fit error and a lower +60 error on issues qualifying for the receipt check. The official evaluator returned `pending_approval`. The owner subsequently approved the release. The packaged comparator remains unchanged.
- [Matched diagnostics](results.json) show better Brier on 35 onsets (.384416 → .353667) and worse Brier on 13 continuing windows (.321505 → .334840). Omitting December 16 reverses the overall matched gain. The validation-selected +60 mixture lost. The separate neural challenger arose after inspecting results. Preserve that distinction in any later report.
- [Original transfer analysis](../68-transfer/README.md) found fewer sub-1% predictions while already wet. At +30 the model lost onset hits, 155 → 133 of 188. This can explain a trade-off in aggregate. It cannot diagnose a particular phone forecast. The grid uses radar alone for the current state. Daily weather probabilities and local tags are not verification labels.
- [Receipt correction](../69-regional-release/results.json) covered 304 slots through 08:16:41 UTC on December 18, 97 with four timely scans, 93 complete at both short leads, 91 complete at +60, 87 with matched Coast. Three were already scored at the short leads. Starting after the last raw forecast dropped **2 / 2 / 5** outcomes, including one wet +15 hit and one matched hour. That correction gave 88 / 88 / 91 eligible rows. The release replay added two dry windows per short lead for 90 / 90 / 91. It left every previously scored value and both policies unchanged. All 91 hour targets were dry and their Brier worsened .000235 → .000634. The incomplete 86-row comparison had suggested a gain. Use each lead's last verified issue and reconcile pending targets. Do not double-count the 28 issues overlapping the earlier station supplement.
- Point versus batch matrix evaluation and ARM versus x86 arithmetic changed alerts at exact cutoff ties. The [serving calculation](../../serving/transitions.py) uses contiguous feature reductions. Preserve full precision, test each inclusive decision and never resolve a mismatch by rounding probabilities.

## Release checklist

1. Check the [active release](../../deploy/README.md), Worker version, latest issue and receipt. Finish or recover a pending transaction before starting another. A model name alone cannot identify the release.
2. Freeze the evidence cutoff. Compare the candidate and serving forecast on identical eligible rows. A tie or loss keeps the incumbent. Record the outcome even on retention. Run the [replays](#replay-and-regression-checks) and obtain specific approval under the [release rules](../../AGENTS.md).
3. Merge one reviewed PR at a time. After each parent merge, check the child against current main. Repeat independent review and CI whenever either commit changes. A matching tree does not waive review. Verify the merged tree and main push CI.
4. Use [coordinated migration](#coordinated-migration-for-each-champion) for model changes. For automatic releases, check the controller and a newer scheduled forecast. Research files also ship in the release.
5. Keep the last verified model as the rollback target. Recompute any dependent decision if the actual predecessor changes.

### Approval scope

- **#54** preserves the research methods and retrospective evaluation. No tracker registry or serving policy changes.
- **#55** uses 75% neural plus 25% Phase 64 at +15 and a radar gate over onset and continuation at +30. Grid cutoffs are `0.3010741730082093` and `0.15644919597714851` on 6,276 eligible rows each. Keep Phase 59 Now and Phase 64 +60. Keep the private `station_radar_30` from Phase 64 for the original matched +30 blend. Never publish that private scalar.
- **#56** uses neural occurrence at +60 and radar weight `0.28895068330204615` on all five probability masses at matched Coast. The grid cutoff is `0.16328606096086296` on 6,277 predictions. The matched cutoff is `0.39052715096511903` on 656 qualifying receipt rows. Leave Now, +15 and +30 unchanged.
- Keep review evidence and approval scoped to each decision. Recheck the workflow and the exact-cutoff tests whenever a serving calculation changes.

## Replay and regression checks

Run in each reviewed checkout. Use locked Python 3.12 and Bun as in [CI](../../.github/workflows/verify.yml). This focused check adapts to the three release trees. Run the full workflow as well. A nonzero exit or a policy mismatch stops promotion.

```sh
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
uv sync --locked --python 3.12
for suite in serving serving/public deploy research/coast-benchmark research/unified; do
  uv run --locked python -m unittest discover -s "$suite"
done
uv run --locked python -m unittest discover -s research/49-coast-combinations -p test_live_client.py
bun test serving/public/*.test.ts serving/location.test.js
uv run --locked python serving/public/asset_routing_test.py
uv run --locked python research/64-regional/decision.py | cmp - research/unified/thresholds-v2.json
uv run --locked python research/65-coast60/decision65.py | cmp - research/unified/thresholds-v3.json
policy_target() {
  if test -f "research/unified/thresholds-$1.json"; then
    printf '%s\n' "research/unified/thresholds-$1.json"
  else
    printf '%s\n' serving/thresholds.json
  fi
}
uv run --locked python research/66-coast-transfer/decision66.py | cmp - "$(policy_target v4)"
if test -f research/69-regional-release/decision69.py; then
  uv run --locked python -m unittest discover -s research/69-regional-release
  uv run --locked python research/69-regional-release/decision69.py | cmp - "$(policy_target v5)"
fi
if test -f research/70-dual-hour/decision70.py; then
  uv run --locked python -m unittest discover -s research/70-dual-hour
  uv run --locked python research/70-dual-hour/decision70.py | cmp - serving/thresholds.json
fi
git diff --check
```

The focused checks supplement the full workflow. A policy comparison proves that the recorded inputs reproduce the selected thresholds. It does not refresh the inputs.

**When rebuilding evidence**, keep separate clean #55 and #56 checkouts. Follow the [original input guide](../68-transfer/README.md#reproduce), then [Phase 69 replay](../69-regional-release/README.md#replay) at #55. Pass its `frozen.npz` and `latest.npz` as FIT_GRID and RECEIPTS to [Phase 70](README.md#reproduce) at #56. Keep private inputs outside Git. If they are unavailable, report the missing verification, never silently regenerate the incumbent from the new code. Check the corrected submission and linked receipt export against the review record. A refresh requires recording new digests and reviewing the changed evidence.

| Check | Acceptance criterion |
|---|---|
| Inputs and labels | Four scans available at issue time. Same issue, target, weight and location on both sides. Sum all five complete minutes centered on target via [rain_target.py](../rain_target.py). Reject gaps, duplicates, future inputs, training overlap, conflicting revisions and digest changes. |
| Decisions | Rank each changed lead by strictly lower weighted Brier. Preserve validation-only F1 separately. After selection, sweep all eligible out-of-training predictions including gaps, group ties, prefer the higher cutoff and use inclusive ≥. Never change probabilities to raise F1. |
| Grid and blend | Reproduce the 561 v2-centered point comparisons within 1e−8 with zero alert flips. Check corners, quiet scans and moving echoes. Require four leads, normalized nonnegative five-class masses and unchanged conditional grid shares. #55 must keep all matched outputs. #56 must keep every shorter lead. |
| Numerical regressions | Test single rows, strided batches and 3,844 cells at fitted cutoffs on Linux ARM and x86. Exercise missing thresholds, stale revisions, swapped leads, old Worker key and the wrong private station scalar. Repeat targeted mutations **only in Linux**. Record survivors, fixes, uncovered files and user-approved exceptions. |
| Performance | Recheck cold and warm moving, quiet and dense builds on the target class. Log elapsed time, peak memory, bytes and missed slots. Prior isolated maxima were 11.63 s for v5 and 13.45 s for v6, about 331 MiB peak. Acquisition and upload were excluded. Verify the whole five-minute deadline in production. |

## Coordinated migration for each champion

Follow [deployment](../../deploy/README.md), [state recovery](../../serving/UNIFIED.md#changing-revisions-and-recovering-state) and [the publisher](../../serving/public/publish.py). The [controller](../../deploy/release.py) rejects automatic staging when migration files differ. Never bypass that guard. Use verified Jetson access and keep all identifiers, keys, backups and account details private.

1. **Prepare.** Check the merged main SHA, green push workflow, matching live Worker and healthy prior issue. Stop the automatic timer and let its service finish. Resolve pending or failed transactions before continuing. Preserve the controller state, release, six cron entries, reader, Worker version and key, private grid, station input, champion snapshot and matching upload receipt. Check free space for staging and rollback.
2. **Stage.** Use the exact merged payload and the reviewed grid environment in an isolated directory on the destination filesystem. Reuse the shared collector, rate limits and cooldowns from #57. Never run competing acquisition loops. Use the next eligible issue strictly newer than saved grid, production records, prior receipt and destination key. Never reuse a prior issue under a new model ID. Keep a ten-minute scan lag and the 25 / 40 / 70 minute forward projections.
3. **Switch.** Coordinate all writers and preserve exclusive ownership of publication. Drain old grid and publication jobs before replacing files. Keep the shared collector running. Under the lock recheck the latest issue in storage and the destination key. If another writer overtook staging, discard the staged issue and rebuild for a newer slot. The [device switch](../../deploy/jetson.py) acquires `publish.lock` and the publisher CLI skips when busy. Do not invoke either under an already-held copy of that lock. Use one lock owner for the coordinated operation, with in-process build, validation, projection and publication. Check the schedule prepared from the prior revision before switching. Stage and validate a fresh snapshot, seed the inactive KV key through the deployment binding with the exact serialized bytes of `project(snapshot)` from the new publisher, atomically install matching files, move the prior receipt aside and switch Worker, private reader and all six scheduled jobs. The old Worker still resolves its prior key and cannot seed the new one. Require the first authenticated upload to write the matching receipt. Do not release writers into mixed state.
4. **Prove delivery.** Check `tel_aviv_unified_v5` / `station_grid_v5` / `regional_transitions_v1` / `regional-grid-v5` / `champion-v5` for #55. For #56 check `tel_aviv_unified_v6` / `station_grid_v6` / `regional_transitions_v2` / `regional-grid-v6` / `champion-v6`. Verify the public projection digest against the receipt. Same issue and digest must be a no-op. Reject older issues and conflicting rewrites. Check signed-out and paired views, history, Coast and another cell, legend, issue, target time, freshness, probabilities and alerts. Observe a **second, scheduled, newer issue within 15 minutes**. Reconcile controller active revision, Worker and issued time before resuming supervision.
5. **Degraded inputs.** Wait up to two minutes for a same-issue station forecast, then use the regional grid without station attribution. Exercise the matched path offline if necessary. Preserve the previous valid snapshot when grid acquisition fails. After six minutes mark delayed and suppress alerts. Expire the fused cell after 15 minutes and other cells after 30. Never backdate a receipt or publish station-only results. Check duplicate, corrupt and missing files, retry behavior and expired responses in isolated tests.
6. **Rollback.** If any switch check fails, stop conflicting writes. Restore the saved release, Worker and versioned key, cron, reader, grid, station input, champion, matching receipt and controller state together. Keep immutable source and production records. Before restoring files record the latest grid, champion, receipt and archived issue. Require a successful issue newer than all of them on the restored version. Record the failure privately, block the failed SHA and check for pending transactions before restarting supervision. Return v6 to verified v5 and v5 to the verified v4 release. If main still carries a failed champion, hold further releases including documentation. First land a reviewed repair or revert that reconciles main with the working release. A later SHA can bypass the block on the failed commit.

## Documentation and cleanup

The [roadmap](../../RESEARCH_ROADMAP.md), [checklist](../../RESEARCH_TODO.md), [current state](../../experiments_log/CURRENT_STATE.md) and [decision ledger](../../experiments_log/DECISIONS.md) distinguish the packaged reference from the live release. Use the [archived policies](../coast-benchmark/DECISIONS.md) for historical comparisons. The [original findings](../68-transfer/FINDINGS.md) predate the final receipt refresh.

**Closeout.** Save sanitized verification reports and private reproduction inputs before pruning. Retain the current and previous working release, any pending release and the matching rollback material. Check `git worktree list`, `git status --short --branch` and remote PR state before removing only clean, merged, task-owned worktrees. Keep parent branches until children have moved to main. Stop only owned test containers and processes. Do not delete shared volumes, source archives or unrelated working files. Check no temporary credential, raw observation or location entered the diff. Verify the controller is healthy after the documentation merge.

## Research queue for the next agent

The following are separate experiments. Neither scientific uncertainty nor a future experiment delays an approved winner. Read the [roadmap](../../RESEARCH_ROADMAP.md) first. Freeze each hypothesis, split and comparator before scoring. Keep entire storms and overlapping windows together, fit only on earlier groups, report paired storm or day intervals and omit-one-group sensitivity. Record negative results too.

| Priority · complexity | Hypothesis and first test | Required evidence before advancing |
|---|---|---|
| 1 · 4 | **Reconstruct corrected inputs.** Compare the next export with `serving/source_store.py` on an observation corrected after issue, an exact-time receipt, a missing scan and a target completed later. | Select the latest revision received by each issue, including insertion order for ties. Never use the globally newest revision. Require exact per-lead key parity, exclusion counts and unchanged v2-centered results. The original export assumes unique observations. |
| 2 · 4 | **Recover +30 starts.** Freeze one 75% conditional / 25% Phase 64 challenger against verified v5 or v6. Validate on earlier folds and check sensitivity to known receipt times. | Report onset hits, clearing errors, calibration and misses at equal false alarms. Keep matched +30 isolated. Only lower paired weighted Brier qualifies for a separate review. |
| 3 · 4 | **Improve +60 continuation.** Freeze a radar-only persistence adjustment trained on earlier storms using recent local strength and motion. Compare against the deployed grid and full station blend. | Report continuing, onset and dry Brier, below-1% wet misses, intensity score and day omissions. When reproducing #56, verify its fit and receipt eligibility conditions on the same Coast history. Never inject observed verification rain into inference. |
| 4 · 4 | **Measure availability after #57.** Compare exact ten-minute lag, [age-adjusted](../67-latency/README.md) 10–25 minute inputs and the latest prior forecast on identical targets. | Report availability and quality separately. Earlier work recovered 537 of 566 slots versus 276, but a prior forecast won on 39 shared targets. Weather corrections lost on mean Brier despite some F1 gains. Keep the active timing contract unchanged. |
| 5 · 3 | **Test geographic transfer.** Apply the [truth protocol](../location/TRUTH.md) to independently verified wet and dry windows beyond Coast. | Report per-site sample size, exclusions, Brier and calibration. The [secondary panel](../68-transfer/secondary.json) had only 22 distinct Bet Dagan targets, all wet. It cannot support a GPS-wide claim. |
| 6 · 5 | **Challenge tracking independently.** Register one challenger on a new unopened window against combined and persistence. Measure displacement and forecast area as diagnostics. | The [learned tracker](../66-evolution/README.md) gained in December (.71962 → .74541) but lost in March (.36055 → .35823). Keep combined. Follow the [mean FSS contract](../62-radar-tracking/TRACKING.md) below. |

Tracking uses only radar. Require at least ten supported storms at every lead, mean FSS gain ≥.01 over each reference, ≥95% defined draws out of 5,000, a positive lower interval bound and positive gains after every single-group omission. Each lead may lose at most .01 in FSS, central CSI and weighted strong-echo CSI. The March comparison had only two fully supported storms. A tracker promotion and a rain promotion require separate decisions.
