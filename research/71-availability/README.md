# How a missing scan blocks four forecasts

**Keep the ten-minute lag and v6. Preserve the other three valid scans when one fails.** The [incident replay](REPLAY.md) reproduced both 25-minute issue gaps by removing two inputs. The [historical comparison](HISTORY.md) found more usable quartets with older scans, but the previous forecast beat the adjusted forecast on the same 39 future targets. Leave the benchmark, tracker, thresholds, publication deadline, station wait and release timeout unchanged.

## Which failure can we fix?

A scan observed at S belongs to issues S + 10, 15, 20 and 25 minutes. Each requires a complete quartet. A station outage alone permits a regional publication after 120 seconds. A missing grid blocks publication even with perfect stations. The release controller needs a newer scheduled issue with matching private, public and upload evidence. Its two timeouts followed gaps with no new local issue to verify.

In the eight missed slots **zero valid replacements are documented**. Each had one missing scan. A valid correction before every deadline could recover at most eight. Without corrections, all eight need a different prediction contract. Even allowing consecutive quartets ending up to 25 minutes earlier than the issue covers only six of these eight at issue time in the ledger. The original rejected bytes and direct success times are missing. Neither a provider outage nor a specific image format follows from the byte count. A synthetic grayscale PNG also produced 951 bytes locally. This does not identify the incident images.

The direct grid stopped at the first failed scan. Coast already requests all four in parallel and the collector can retain individual scans after a valid listing. If neither job supplies the remaining scans, a later correction can coincide with another scan becoming unavailable. We tested this separately from the incident.

| Offline control | Result |
|---|---|
| Cold grid cache, previous issue on disk, no other writers. First scan returns 404 at T+185 s, succeeds at T+245 s. Last scan becomes unreachable at T+240 s. | Original grid retained the old issue. Continuing through the current quartet produced the correct grid on the final tick. Both policies used five requests. |
| Repeat with a shared negative marker | Original grid skipped three available scans. Revised grid cached all three and made zero additional requests on an immediate repeat. It still refused the incomplete quartet. |
| First scan returns 404 at T+30 s, three downloads take 11 s each | The initial patch repeated the failed request in an older candidate after the marker expired. Skipping overlapping failed candidates reduced seven requests to four. A correction at T+90 s needed one transfer. |
| Valid exact quartet, then one or both scans persistently absent | Both policies issued 14, 10 or 6 forecasts respectively. No improvement for persistent loss. Healthy and common champion files matched byte for byte. |
| Invalid PNG then correction, timeout, concurrent readers, HTTP 429, bad checksum, reused cache slot | Existing shared cache handles recovery. Tests check validation, one transfer across racing readers, retry boundaries, host cooldown, deadline and timestamp identity. |
| Station missing, late grid, upload failure, duplicate publication, wrong release | Publisher tests cover regional fallback, the last-minute check, retry and receipt deduplication, immutable issues and migration rejection. |

Run the [radar tests](../../serving/test_radar_recovery.py) with `uv run --locked python -m unittest discover -s serving -p test_radar_recovery.py`. The change can move up to three requests earlier on a cold failed tick, or add them if the grid would never have tried again. It adds no scheduled job, parallelism or retry loop. Each current scan gets one lookup within the existing 50-second acquisition budget and slot boundary. The cache still serializes writers across jobs. Host cooldown and deadline errors stop acquisition. Lock waits and computation can consume remaining publication time. Older candidates skip windows containing a scan already rejected or deferred on this tick. Other older windows stop at their first failure.

## Wider archive

A read-only check found active revision `441f2ed`, v6 and a matching 11:20 UTC snapshot and upload digest. Installed controller files matched the checkout. The current and saved cron entries from the predecessor of #57 through #58 used direct grid and direct Coast with an auxiliary cache. Only the collector issues radar receipts. The v4 incident at 08:15 is separate. Three collector rejections and 16 Coast unsupported responses concerned that scan. The 08:25–08:40 slots were missing. The 08:45 grid used newer scans and the controller verified 08:50.

We counted distinct production issue keys in a single read transaction. The rows partition 2,249 five-minute slots from December 10 at 16:00 through December 18 at 11:20 UTC. There were 2,008 grids and 1,987 Coast records. Champion capture began December 17 at 11:00. We split each model at its first archived issue. We isolated the uncertain #57 staging interval between the first staging attempt and the verified scheduled slot. All intervals end before the next row. Fusion counts use non-null champion Coast cells. Delays are nearest-rank seconds from issue to local publication. Gaps measure successive archived champion labels within a row. Missing archives can include capture failures and scheduled maintenance.

| Start UTC | Model | Slots | Grid | Coast | Champion | Fused | P50/95/99 | Longest gap, min |
|---|---|---:|---:|---:|---:|---:|---|---:|
| Dec 10 16:00 | Before champion capture | 1,956 | 1,800 | 1,783 | — | — | — | — |
| Dec 17 11:00 | v1 | 104 | 86 | 83 | 83 | 73 | 121/242/278 | 100 |
| Dec 17 19:40 | v2 | 11 | 11 | 11 | 11 | 11 | 122/241/241 | 5 |
| Dec 17 20:35 | v3 | 102 | 67 | 67 | 66 | 61 | 121/241/242 | 100 |
| Dec 18 05:05 | v4 before #57 | 30 | 14 | 13 | 13 | 12 | 121/268/268 | 80 |
| 07:35 | v4 transition | 6 | 2 | 2 | 2 | 2 | 121/288/288 | 25 |
| 08:05 | v4 after #57 | 16 | 12 | 12 | 12 | 12 | 62/181/181 | 25 |
| 09:25 | v5 | 4 | 4 | 4 | 4 | 4 | 62/181/181 | 5 |
| 09:45 | v6 | 20 | 12 | 12 | 12 | 12 | 62/241/241 | 25 |

We selected the highest committed revision ID per Coast minute for verification and used [complete centered windows](../rain_target.py). Before champion capture the grid covered 138/145 wet and 1,662/1,811 dry Now windows. At +15 and +30 the corresponding counts were also 138 and 1,662, at +60 they were 143 and 1,657. All complete champion-era targets were dry. The v6 segment lacked 4/7/10/16 labels at Now/+15/+30/+60. Earlier segments had complete labels. Short and differently selected periods cannot establish an effect of #57.

Retained journal diagnostics start around 06:05 UTC on December 18. Before 07:35 there were 53 public deadline warnings, which can repeat for the same stale grid. Earlier Coast curl exits included 15 radar HTTP failures (22) and ten radar timeouts (28). From 08:05 through 11:24 the radar collector reported 59/13/70 requests in v4/v5/v6, including listings. Coast logged 16/0/30 unsupported frames, 9/1/10 radar transport failures and 1/1/7 radar 404s. The selected 77-minute capture alone includes 55 collector requests. The public tag was silent there. No upload failure is established. Provider request totals across jobs, station retries, production resource use, edge delays and exact correction times remain unknown.

## Release recommendation

1. Review acquisition and offline evidence together. Keep any prediction or evaluation change in a separate, explicitly approved PR. Do not promote an older quartet or interpolate a missing frame from these results.
2. After separate release approval, compare distinct issued, fused, archived and uploaded labels per slot. Count radar request events by scan across the three jobs, including attempts after rejection. Track time from first valid response to publication, 429s, retry suppressions, deadline misses and delay percentiles. Check the direct cache separately from the receipt ledger.
3. Block release on any changed healthy output, invalid quartet, early retry, incorrect alert or timestamp, conflicting issue, receipt mismatch or failed scheduled verification. Investigate sustained increases in provider requests or missed slots. Follow [coordinated recovery](../../deploy/README.md#verification-and-recovery) for a regression. Restore the previous verified v6 release and its matching schedule, reader, snapshot, receipt and Worker. Keep v5 as the model rollback. Require a newer verified publication.
