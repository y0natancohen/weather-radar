# From regional rain experiments to production

**Historical study.** The original 3,465 tests per lead predate the completed receipt windows and radar recovery in #57. The [release handoff](../70-dual-hour/COMPLETION.md#what-the-evidence-says) records the 3,555 / 3,555 / 3,556 paired comparisons, recovered wet case, receipt regressions and cutoff parity fix. Use the [release checklist](../70-dual-hour/COMPLETION.md#release-checklist) for current operations.

Plan dated 18 December 2026. Base `1c6a021` (PR #53). [Evidence and limitations](FINDINGS.md) · [Experiment protocol](../65-transitions/PROTOCOL.md) · [Release rules](../../AGENTS.md) · [Operations](../../deploy/README.md)

## Recommendation

Use **three sequential PRs**. Preserve the evidence first. Decide +15 and +30 independently, then ship the winning subset together in one coordinated release. Keep +60 at Phase 64 for that release. Evaluate the neural +60 challenger separately against both the regional and matched Coast paths. This avoids two migrations for the short leads and isolates the experiment that intentionally changes the matched Coast forecast.

| PR and proposed branch | Scope | Merge outcome |
|---|---|---|
| A · `docs/rain-promotion-stack` | Research code, aggregate results, findings, roadmap and this plan, based on PR #53 | No model, threshold, reader, schedule, benchmark registry or workflow change. |
| B · `feat/regional-rain-transitions` | Export the two fixed candidates, verify them, run the decision pipeline and include the winning model, thresholds, readers and release checks together | One new champion if either lead wins and approval is granted. With no win, merge only the evidence and retain v4. |
| C · `research/dual-flow-hour` | A distinct +60 decision with an explicit matched Coast comparison | Publish a winning, approved change with its readers and decisions in this PR. Otherwise record retention. |

Branch each successor from the merged parent, refresh the base and record its SHA. Prepare the independent +60 calculations offline in parallel if helpful. Recompute affected evidence against the actual predecessor before review. A new main commit invalidates the previous review pair. No release waits for more observations. No live comparison traffic.

## Decision contract

1. Recheck main, the active release record, model and policy digests. If they differ, name both revisions and rescore the affected comparator. This document describes the merged reference. Confirm live state during release. Use one configured `ChampionPredictor` and one immutable snapshot per issue.
2. Use [rain_target.py](../rain_target.py) for every outcome. Sum all five minutes centered on the target. Exclude missing minutes from both sides. Match issue, target, location and sampling weight, reject duplicates and preserve exclusion counts. Separate simulated history from actual receipt times. Use the latest verified eligible evidence at decision time and publish a separate table for any additions to the original panel. Keep the historical eligibility rules and v2-centered hashes for reproduction.
3. For the regional grid, compare **weighted Brier at each lead** on the Phase 64 pooled test panel against that lead's incumbent. Preserve its historical sampling weights and unit receipt weights. A strictly lower score wins. Ties and losses retain the incumbent. Reject mismatched rows or invalid predictions before ranking. Report equal-lead mean as a summary. Do not offset one lead's loss with another's gain. Keep unmatched regional fallback scores separate from matched Coast.
4. Report precision, recall, F1, false alarms, misses, starts, continuations, clearing, below-1% misses, calibration, five-class ranked probability score, receipt-only, unweighted and secondary-site results. Use validation-only alert cutoffs for these comparisons. Show 5,000 paired storm/day draws and single wet-storm omissions. Report regressions explicitly. These diagnostics explain risk. Brier alone ranks binary probabilities. Incomplete verification or an incorrect contract must be fixed before release.
5. After selection follow the [decision pipeline](../coast-benchmark/DECISIONS.md). Use the exact weighted F1 sweep on all eligible out-of-training predictions for each changed product and lead, including eligible gap rows. Group equal probabilities, choose the higher cutoff on ties and use inclusive `p >= cutoff`. Preserve probabilities. Reproduce unchanged policies from their own archives. Retain separate refit and earlier-only metrics. A regional change is not a Coast promotion.
6. Present the exact model, populations, decision method, unrounded thresholds, affected readers and rollback revision for explicit approval before merge or activation. Agreement to this plan does not approve unspecified results. Apply the full independent review and CI procedure below to each PR, including A.

## A · Preserve the experiment

The new files under `research/65-transitions/`, `research/66-evolution/`, `research/67-latency/` and `research/68-transfer/` carry the experiment from `8718231`. The [replay guide](README.md#reproduce) lists the private input requirements. Keep only aggregate outputs, model parameters, tests and documentation in Git. Keep `research/65-coast60/` intact. The two studies share a number and address different tasks.

| Task · complexity / 10 | Input and output | Done when |
|---|---|---|
| A1 · 2 | Bring the four research directories onto the PR #53 base. | All four test suites pass and all three prior decision files reproduce byte for byte. |
| A2 · 2, after A1 | Create this plan and FINDINGS.md. Update RESEARCH_ROADMAP.md, RESEARCH_TODO.md and experiments_log/DECISIONS.md. | The roadmap links to the evidence, the ledger distinguishes both 65 studies and the diff contains no serving changes. |

## B · Prepare and decide the short leads

Start with the fixed selection. The neural fit uses a shared trunk, three seeds and a lead indicator. Evaluate only the +15 output. At +30 use the three conditional regressions fitted on the Phase 64 design without the constant column. The estimator intercept supplies that constant. Never supply an observed present rain state, a user tag, or a later scan.

| Task · complexity / 10 | Dependency | Input → output and verification |
|---|---|---|
| B1 · 3 | A | Pin the Phase 64 model, regional archives, Phase 68 selection and v4 policy hashes in the new release evidence. Reproduce the original 3,465 test rows and 6,186 eligible cutoff rows per lead. A missing or reordered issue must fail. |
| B2 · 4 | B1 | Export the verified neural means, scales, seeds, widths and three parameter sets from the neural fit. Store the channel order and class mapping. Replaying all +15 probabilities must match the research predictions. |
| B3 · 3 | B1 | Serialize +30 gate, onset and continuation coefficients and intercepts from the existing training masks. Verify the positive class is rain for each binary model. Compare against scikit-learn before discarding estimators. |
| B4 · 4 | B2 | In the grid, share the four scans, rank and mask flows and existing neural coverage. Reconstruct the +15 point, two local ranks, motion-weighted neighborhood, separate flow summaries and dual coverage. Compare the inputs at the Coast point, edges, corners and on quiet scans with the point implementation. |
| B5 · 4 | B2–B4 | Apply the candidate equations below in NumPy. Compare point and 62×62 grid probabilities with the offline implementation. Target absolute error ≤1e−8 on the same inputs. Resolve any threshold flip, even inside tolerance. |
| B6 · 3 | B5 | Retain the Phase 64 conditional intensity shares and rescale only wet mass. Check finite nonnegative five-class rows summing to one, including dry and fully wet extremes. Keep Phase 59 Now and regional +60 identical. |
| B7 · 4 | B6 | Replay phase-aligned rows and all 561 v2-centered fallback snapshots. Score both sides and record exclusions, uncertainty, diagnostics and per-lead verdicts. Check matched Coast outputs at all leads before and after. All matched probabilities and decisions must agree. |
| B8 · 3 | B7 | Remove losing paths and unused fit parameters from the release. Refit only winning cutoffs. Regenerate the compact replay evidence and match the generated policy to the serving file. For retention, stop production edits and record the decision. |
| B9 · 4 | B8 | Bind the winning grid, thresholds and public key to one new identity. Keep the existing station combination logic. Exercise both readers and the issue store against valid, stale, duplicate, conflicting and old-revision snapshots. |
| B10 · 3 | B9 | Measure cold and warm latency, peak memory, forecast size and deadline misses on identical dry, moving and dense grids on the target class of hardware. Confirm no added provider requests and no regression in successfully issued scheduled slots. Attach evidence, then follow review and cutover. |

Work through each row as a sequence of short edits and checks. Start with the fixtures, then implement the transformation and verify its output. If both short leads lose, skip B9 and B10 and record retention. Run long replay jobs separately from editing. Do not deploy training packages. The following is a numerical specification for tests. Inputs are arrays for a grid row or point batch.

```python
# Use the same feature order and transformations as neural.features and neural.infer.
z = np.clip((x15 - mean) / scale, -6, 6)
z = np.column_stack((np.ones(len(z)), z))
members = []
for hidden, output in layers:
    features = np.column_stack((z, np.tanh(z @ hidden)))
    joint = softmax(features @ output, axis=1)
    members.append(joint[:, 1] + joint[:, 3])
p15 = 0.25 * base15 + 0.75 * np.mean(members, axis=0)


def probability(fit):
    return expit(x30 @ fit["coef"] + fit["intercept"])


gate = probability(now_fit)
p30 = (1 - gate) * probability(start_fit) + gate * probability(continue_fit)
classes = np.column_stack((1 - p15, p15[:, None] * shares15))
```

For a small deterministic fixture, base .2 and neural .6 yield .5 at +15. Gate .75, onset .1 and continuation .9 yield .7 at +30. Test both gate endpoints. Reuse the existing reflection rules at the two different projection margins. Preserve the learned quiet-scan prior. A missing scan or corrupted parameter must never silently yield a dry prediction.

### Expected replay on the original data

| Regional lead | Incumbent → candidate Brier | Earlier-cutoff F1 | Candidate full-refit cutoff for comparison only |
|---|---|---|---|
| +15 | .026187 → .025048 | .7463 → .7373 | .30107417300820927 |
| +30 | .033127 → .032243 | .5583 → .5508 | .15644919597714851 |
| +60 | .047974 → .047974 | .4020 → .4020 | Keep the existing grid cutoff |

Generate cutoffs from forecasts. Never copy rounded values into a release. On this panel both leads winning would imply .035088 regional mean Brier and .040700 receipt-only mean, compared with .035763 and .040107. The [documented tradeoffs](FINDINGS.md) include a +30 recall loss. Preserve the matched Coast +60 cutoff .3927509750748537 and the exact regional blend weight .2642137976492278.

In `serving/grid.py`, save the original Phase 64 station +30 wet probability privately on the same issue before overwriting regional probabilities. In `serving/predictor.py`, apply that scalar only to a matched station, mixing all five class masses at weight .43068643150024627. Keep the matched +30 cutoff .45215309234592205. Drop the scalar from every champion snapshot. Reject invalid station inputs, including mismatched issues presented as matched. A missing station uses the regional result. Pin historical v4 decision validation to the archived v4 model and policy.

### B file manifest

All paths are relative to the repository root. Proposed names assume v4 is still the parent.

| Action | Files and purpose |
|---|---|
| Create | `research/69-regional-release/export.py` for B1–B3, `research/69-regional-release/evaluate.py` for B7, `research/69-regional-release/decision69.py` for B8, `research/69-regional-release/test_decision69.py` for replay, missing labels, ties and digest failures. |
| Create | `research/69-regional-release/results.json`, `research/69-regional-release/decision.json`, `research/69-regional-release/README.md`, compact public-gauge `research/69-regional-release/lead15.npz` and `research/69-regional-release/lead30.npz` for winning leads only. Include issue, split, weight, five readings, features, probabilities and hashes. Keep private radar, device data and training caches out. |
| Create on promotion | `serving/transitions.json` for the winning fits, `serving/transitions.py` for pure inference, `serving/test_transitions.py` for point/grid parity. Archive the exact v4 policy as `research/unified/thresholds-v4.json`. |
| Modify on promotion | `serving/regional.py` to share projections and apply selected wet probabilities, `serving/grid.py` for the new grid identity and receipt version, `serving/champion.json` and `serving/thresholds.json` for the bound policy. Use `station_grid_v5` for the new private input contract. Use new identifiers `regional_transitions_v1`, `regional-grid-v5`, `tel_aviv_unified_v5` and `champion-v5` in `serving/public/worker.ts` and the corresponding producers and configuration. |
| Modify on promotion | `serving/test_regional.py`, `serving/test_grid.py`, `serving/test_predictor.py`, `serving/test_mobile.py`, `serving/public/test_publish.py`, `serving/public/worker.test.ts`, `research/49-coast-combinations/test_live_client.py` for identity, numerical parity, fusion, thresholds, stale data and ordering. |
| Modify on promotion | `research/66-coast-transfer/test_decision66.py` and `.github/workflows/verify.yml` to compare historical v4 to its archived policy and the new decision to live thresholds. Retain v2 and v3 checks. Add research and release suites within the CI time budget. Update `serving/UNIFIED.md`, `serving/README.md`, `research/coast-benchmark/DECISIONS.md`, `RESEARCH_ROADMAP.md` and `experiments_log/DECISIONS.md`. |
| Preserve | `serving/regional.json` as the Phase 64 base for shares and retained leads, `serving/coast_binary.py`, `serving/nowcast.py`, `research/rain_target.py`, pinned benchmark inputs, `research/62-radar-tracking/tracker_champion.json`, the Worker response schema, deployment controller and cron cadence. |

Keep historical replays reproducible. The Phase 66 Coast freeze path calls the grid. Use the pinned v4 checkout when regenerating its historical grid results. Do not run its freeze command against the new champion to recreate the old reference.

## C · Decide +60 separately

The primary +60 mixture lost. The standalone neural occurrence model emerged from looking at replay scores. Freeze that model and the current station weight before any further comparison. The historical plan used one Coast history. Its 561 v2-centered issues from November 26 to December 6 set a secondary weight. The December receipt log supplied a check on issues with a timely radar quartet and a matched station forecast. Preserve +30 v4 and reconstruct all eligible supplemental rows with the same as-of evidence. Report missing radar separately from missing labels. Reuse every eligible archived issue available at decision time. Label reused storms as retrospective even if a different engineer reruns the evaluation.

| Task · complexity / 10 | Dependency | Input → output and verification |
|---|---|---|
| C1 · 3 | B decision | Record exact incumbent and fit hashes. Use the same three-member neural model as B2 with the +60 indicator, 70-minute normal projection and +60 inputs. Preserve all other outputs. Check the original .047047 pooled score and explain any difference before ranking. |
| C2 · 4 | C1 | Compare regional +60 with the current regional forecast. Report full and reduced panels, day omissions, missing scans, 268 on-time and 252 delayed checks from the original December replay. Keep older scans out of the normal serving contract. |
| C3 · 4 | C1 | Blend all five classes for each eligible Coast issue using the fixed weight. Compare complete candidate and incumbent forecasts, including +15/+30 parity. Reproduce historical v4 matched +60 Brier .150456 on 561 weight-fitting rows and .063225 on the original 569 qualifying receipt pairs. Preserve the extra eight verified windows. Test no match, stale station and invalid station data. |
| C4 · 4 | C2, C3 | Apply the regional rule. For matched Coast, run `promote.py` and explicitly compare equal-lead Brier with the current served blend on the exact v2-centered keys. The packaged benchmark reference predates the serving champion. The PR #52 safeguard required a strict gain in equal-lead Brier on those keys and a +60 gain among matched forecasts with timely scan receipts. These were historical release conditions. Report onset separately. |
| C5 · 3 | C4 | If both paths win, release together. If only regional wins, keep the incumbent input inside the matched blend and test exact station parity. If only the blend wins, confine the new projection to the station calculation and keep the regional grid unchanged. Re-evaluate any such composite before approval. If it cannot reproduce the winning and retained paths, keep the incumbent. |
| C6 · 3 | C5 | Refit changed cutoffs on the corresponding eligible archives. Run the same reader, performance, migration and rollback checks as B. Publish one approved result or record retention. |

For C3, use the existing `blend(coast, regional, REGIONAL_WEIGHT_60)` on each class. Derive wet probability as one minus dry mass. Preserve the approved zero-wet handling. Only combine inputs with the same issue. No client can request an expert.

Create `research/70-dual-hour/evaluate.py`, `research/70-dual-hour/decision70.py`, `research/70-dual-hour/test_decision70.py`, `research/70-dual-hour/results.json` and `research/70-dual-hour/README.md`. For winning paths also create `research/70-dual-hour/decision.json` and the relevant compact archives `research/70-dual-hour/lead60.npz` and `research/70-dual-hour/coast.json.gz`. Preserve the immediately preceding policy in `research/unified/thresholds-v5.json` if B promoted v5. If B retained v4, archive v4 instead. Apply B's manifest only to affected paths. For changed fusion, update `serving/predictor.py` and its tests, bind the new Coast policy to the new predictor, and keep old decision code pinned to its historical inputs. Increment the model, receipt and KV revisions from the actual parent. Never reuse a live key with a different distribution.

## Verification and review

Run from the repository root with the locked Python 3.12 environment. The following checks apply to A and the v4 baseline. For B and C, compare each historical decision with its archived thresholds and the newest with `serving/thresholds.json`.

```sh
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
uv sync --locked --python 3.12
for suite in research/64-regional research/65-coast60 research/66-coast-transfer research/65-transitions research/66-evolution research/67-latency research/68-transfer serving serving/public deploy
do
  uv run --locked --with scikit-learn==1.7.2 python -m unittest discover -s "$suite"
done
uv run --locked python research/64-regional/decision.py | cmp - research/unified/thresholds-v2.json
uv run --locked python research/65-coast60/decision65.py | cmp - research/unified/thresholds-v3.json
uv run --locked python research/66-coast-transfer/decision66.py | cmp - serving/thresholds.json
bun test serving/public/*.test.ts serving/location.test.js
git diff --check origin/main...HEAD
```

For B, use the [Phase 69 replay commands](../69-regional-release/README.md#replay). CI replays the checked-in compact data without fitting networks or accessing private archives. Check the archived v4 policy separately and run the public asset routing test.

For C, follow the [hour replay](../70-dual-hour/README.md#reproduce) for the [Coast decision](../coast-benchmark/DECISIONS.md#prepare-f1-thresholds-for-a-champion). Set DATA to the same benchmark parent used in B. Use the Phase 69 grid reconstruction as FIT_GRID and its receipt export as RECEIPTS. The historical evaluator emits the exact submission and an archive bound to its digest. The commands retain its required flag and output names. Use a fresh output directory when evidence changes.

```sh
hour=research/70-dual-hour
out=.radar-week/70
uv run --locked python "$hour/evaluate.py" --panel "$D" --data "$DATA/v2-centered" --frozen "$FIT_GRID" --latest "$RECEIPTS" --output "$out"
uv run --locked python research/coast-benchmark/promote.py --data "$DATA" \
  --candidate "$out/predictions.csv" --archive "$out/later.json.gz" --output "$out/decision"
uv run --locked python -m unittest discover -s "$hour"
```

A rejected submission cannot replace the matched forecast. A pending approval still requires the explicit incumbent comparisons in C4. Require rejection tests for a tie, incomplete centered labels, duplicate issues, wrong model, altered digest and overlapping training rows. CI must rerun the C suite and compare the generated policy byte for byte. Run the full [workflow](../../.github/workflows/verify.yml) for every PR. Keep mutation tests on **Linux only**. Target swapped leads, missed square roots, reversed mixture weights, threshold equality, stale scans and wrong Worker keys. Correct meaningful survivors and document verified equivalent or harmless changes under the applicable approval.

For every PR, use signed conventional commits. Read the branch before committing or pushing. Assign an independent reviewer using the code-review skill to the entire base-to-head diff. Fix findings and repeat until the current commit pair is explicitly approved. Record both SHAs, verdict, tests, gaps and applicable user approval on the PR. Require green checks, no unresolved material risk and the approved exact diff before merging. Verify main CI as well.

## Coordinated production cutover for a winning release

The [controller](../../deploy/release.py) flags champion and threshold files as migrations. The timer alone cannot activate B or C. Follow the [release runbook](../../deploy/README.md) and [state migration](../../serving/UNIFIED.md#changing-revisions-and-recovering-state). Use the verified Jetson access procedure before touching the device. Keep host details, keys and state private.

| Task · complexity / 10 | Dependency | Action and exit condition |
|---|---|---|
| R1 · 2 | Approved merge and green main CI | Confirm the latest merged SHA, active release, Worker revision and current public issue. Resolve any pending transaction first. Preserve the previous checkout, policy, schedule, reader, immutable file, receipt and public key for rollback. |
| R2 · 4 | R1 | Stage the exact reviewed build and matching readers. Coordinate the timer and publisher under the existing locks. Use a clean same-filesystem staging directory with new-revision inputs for a strictly newer issue. Validate model, four leads, scan timestamp, five probabilities, station overlay and thresholds. Reject old or corrupt saved state. |
| R3 · 4 | R2 | Seed the versioned key before switching the Worker. Follow the locked snapshot and receipt handoff. Switch the six scheduled jobs and private reader to the same revision. Verify upload digest and public/private agreement before releasing the lock. Repeating the same issue and digest must be a no-op. Reject older issues and conflicting rewrites. |
| R4 · 3 | R3 | Check a signed-out browser, paired browser, archived issue, a regional coordinate and the station cell. Verify legend, model, timestamps, thresholds and probabilities. Observe a newer scheduled issue within 15 minutes with the matching digest. A missing station may yield a valid regional issue. Exercise the matched path in replay if unavailable live. Record the revision and verification times. |
| R5 · 3 | Any failed cutover check | Stop conflicting writes. Restore the previous Worker and key, release, schedule, reader, matching file and receipt as a unit. Verify restored output and a newer issue. Preserve failure evidence, reconcile controller state, block the failed SHA and restart normal supervision only after consistency checks. |

Use the existing five-minute schedule and provider caches. Preserve source rate limits and retry guidance. Keep the previous valid snapshot on acquisition failure. Never label old scans as fresh. Preserve delayed status after six minutes, expiry at 15 minutes for a fused cell and 30 minutes for regional cells, and the +15 publication deadline. Do not store personal positions or raw observations in the PR.

## Separate research decisions

- **Standalone tracker** stays at combined. Follow [the FSS contract](../62-radar-tracking/TRACKING.md#when-the-champion-changes) for an independently registered challenger. The March sample fails both minimum support checks. Do not modify its registry in the rain release.
- **Scan age** stays a separate proposal. Compare available archived issue and target pairs, report coverage and accuracy separately, and preserve original target timestamps. Older scans require a versioned contract because today's Worker enforces an exact ten-minute lag. No age adjustment ships in B or C.
- **Surface observations** remain diagnostic. Any separate alert score needs its own explicit policy decision. The present contract thresholds the selected wet probability directly. Do not add a second alert model or provider requests to this stack.
