# Two gaps on 18 December 2026

**Each missing radar scan alone removed four issues in a controlled v6 replay.** The production archive had 6 of 14 issues between 09:50 and 10:55 UTC. This selected incident window cannot estimate ordinary availability.

## Reproduce locally

Use locked Python 3.12 at the repository root. The tests use four tracked wet PNGs. The audit additionally needs the original private evidence directory in `CAPTURE`. Keep its output private.

```sh
uv run --locked python -m unittest discover -s research/71-availability -p test_replay.py
uv run --locked python research/71-availability/replay.py "$CAPTURE"
bun test serving/location.test.js serving/public/worker.test.ts
```

[The audit](replay.py) pins the SHA-256 manifest, checks each file, matches the two CSV exports against the JSON and checks all 2,816 nonblank journal messages against the full traces. It joins the production schedule, ledger receipts, direct errors, grid candidate decisions, product and archive clocks, and previous targets. Times in this report use UTC. IMS filenames use the production Asia/Jerusalem conversion. The Coast client converts issue minutes to epoch seconds before shared acquisition.

## What happened in each slot

The error columns count **Coast** terminal radar errors and concurrent station or minute-gauge timeouts by journal interval. The grid columns count warnings for all candidates and five-minute issue labels returned by grid runs. A warning about a deferred scan means the shared retry marker prevented that request. The separate scan age column uses the youngest consecutive quartet in the collector ledger at the issue cutoff, allowing ages 10 through 25 minutes. The last column shows local champion publication. Every published issue had both matching input archives. A dash means no qualifying row in this extract.

| Issue | Radar scan with errors | Unsupported | Radar timeout | HTTP 404 | Station / gauge timeout | Grid deferrals | Prior returns | Grid exhausted | Scan age (min) | Published |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 09:50 | 09:40 | 0 | 1 | 0 | 1 / 0 | 1 | 1 | 0 | — | 09:52:02 |
| 09:55 | — | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 10 | 09:56:02 |
| 10:00 | — | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 15 | 10:01:02 |
| 10:05 | 09:55 | 3 | 2 | 0 | 1 / 0 | 5 | 5 | 0 | 15 | — |
| 10:10 | 09:55 | 3 | 2 | 0 | 0 / 0 | 10 | 5 | 0 | 20 | — |
| 10:15 | 09:55 | 4 | 1 | 0 | 1 / 0 | 15 | 0 | 5 | 25 | — |
| 10:20 | 09:55 | 4 | 1 | 0 | 0 / 0 | 15 | 0 | 5 | — | — |
| 10:25 | — | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | 10 | 10:26:01 |
| 10:30 | 10:20 | 2 | 2 | 1 | 0 / 1 | 5 | 5 | 0 | 15 | — |
| 10:35 | 10:20 | 5 | 0 | 0 | 1 / 0 | 10 | 5 | 0 | 20 | — |
| 10:40 | 10:20 | 4 | 1 | 0 | 1 / 0 | 15 | 0 | 5 | 25 | — |
| 10:45 | 10:20 | 5 | 0 | 0 | 0 / 1 | 15 | 0 | 5 | — | — |
| 10:50 | 10:40 | 0 | 0 | 1 | 1 / 1 | 2 | 0 | 1 | — | 10:52:02 |
| 10:55 | — | 0 | 0 | 0 | 0 / 1 | 0 | 0 | 0 | 10 | 10:57:01 |

During the eight missed slots, 40 of 40 current grid attempts hit a retry marker for the missing scan. Including older candidate windows gives 90 deferrals. The grid returned the previous issue 20 times and exhausted all candidates 20 times. Coast had 40 radar errors for those two scans, including 30 unsupported 951-byte bodies, nine curl 28 timeouts and one 404. The bodies are absent. The logs cannot identify the rejected image field or the cause of the timeouts. Successful direct fetch times, full cache contents and total network requests remain unknown.

At 10:50 the grid also logged a transport error for the older 10:45 candidate. Coast saw a 404 for 10:40 at 10:50:45. The grid published at 10:51:23, about 38 seconds after the journal error. This bounds the observed recovery interval from that error to the grid snapshot. No correction timestamp survives. Coast logged missing timely motion inputs and used the existing [Phase 51 fallback](../coast-transfer/production.py).

## Two different clocks

The 09:40, 09:50 and 10:40 collector receipts followed grid publication by 123, 3 and 123 seconds. Only 3 of 14 exact quartets qualified in the ledger at issue time. Allowing older quartets gave 10 of 14, including six of the eight gaps. The extract starts at 09:25, so it cannot rule out older alternatives at 09:50. Keep the 16 ledger revision IDs and payload digests from the separate read-only check private. No matching valid revision for either missing scan appeared there.

The local champion delay had nearest-rank P50/P95/P99 of 62/122/122 seconds across six issues. Both longest issue gaps were 25 minutes. Across the 4,078 integer seconds from 09:52:02 through 10:59:59, immediate access at local publication would give 1,555 fresh seconds (25 min 55 s) and 2,523 delayed seconds for regional cells. All six snapshots had station fusion in the archive check. With the 900-second expiry the fused cell would have 1,140 delayed and 1,383 expired seconds. The first 122 seconds lack a preceding snapshot in the extract. The Worker marks delays above 360 seconds and expires other cells at 1,800 seconds. The page tests check that delayed responses suppress rain signals. Actual screen alerts and edge visibility remain unknown.

The capture records local files. It contains no upload receipt bodies. The [v6 handoff](../70-dual-hour/COMPLETION.md) records a checked receipt at 09:50. The controller timed out at 10:20:31 and 10:43:09 without a newer issue, then verified the scheduled 10:55 publication at 10:57:15. No timeout change is warranted. The earlier 08:15 scan incident on v4 remains separate.

## Intervention and limits

[The test](test_replay.py) cycles the same four wet fixtures across the schedule, substitutes a persistent 404 for one or both scan IDs, and exercises the direct grid, disk cache, v6 compiler and previous-file preservation. It holds station input absent in every arm. It retries once per minute through the slot on failure, then checks the compiler at 120 seconds or after the last attempt, whichever comes later. It never uploads. This tests the effect of unavailability independently of the rejected images’ cause.

| Unavailable input | Distinct local issues | Missing labels |
|---|---:|---|
| Neither | 14/14 | None |
| 09:55 | 10/14 | 10:05 through 10:20 |
| 10:20 | 10/14 | 10:30 through 10:45 |
| Both | 6/14 | Both groups |

Each blocked scan received 20 synthetic requests. Restoring either scan recovers its four labels. Every common champion file matched the healthy SHA-256 byte for byte. A local four-test run used 41.45 s user CPU, 0.61 s system CPU and 610 MB peak resident memory for the whole suite. The simulated issue clock excludes compute time. These figures cannot predict Jetson deadlines.

With no valid replacement, acquisition alone recovers 0/8. With every required scan corrected in time the synthetic ceiling is 8/8. The capture cannot narrow the actual counterfactual. The last local issue covered identical Now and +15 targets only at 10:15 and 10:40, via its original +15 and +30. At those times it was delayed and its fused cell had already expired. Reusing the prior issue adds zero new issues. Advancing older scans needs a new prediction and reader contract. The capture contains no complete verification labels or radar bodies for scoring that change.

A separate read-only check matched the archived 10:00 and 10:25 fused predictions by original target timestamp to complete centered Coast labels. Their +15 predictions scored .000220 Brier against the two missed Now targets. Their +30 predictions scored .000234 against the two missed +15 targets. All four labels were dry and none crossed its original cutoff. These are historical values only. The fused cell expired exactly at each comparison time. We have no paired replacement predictions for these targets.
