# Keep the station forecast expiry at 15 minutes

On December 29, 2026, we decided to keep the 15-minute station expiry, the 30-minute regional expiry and the six-minute delay warning. Delayed forecasts remain ineligible for rain alerts.

Extending the station expiry to 20 minutes would have covered one five-minute interruption after rain cleared. All five readings were provisionally dry. Extending it to 25 or 30 minutes added nothing further in the uninterrupted v7 period. One interruption gives little evidence of a repeatable benefit during rain.

## When to revisit

Reopen the decision if the 15-minute expiry repeatedly leaves the station forecast unavailable during rain across separate storms, especially at onset. Check the publication archive against finalized gauge readings. Count distinct interruptions and storms as well as minutes.

Replay all four lifetimes on the same current-version calendar. Measure additional wet minutes, interruption duration and freshness. Compare onset and clearing on matched targets and score newly visible minutes separately. Look for a consistent wet-weather benefit before proposing a change. Follow the [current evaluation contract](../coast-benchmark/DECISIONS.md) for new forecast comparisons.

## What readers could have seen

At each minute start, the replay selected the latest locally published issue and applied the expiry for its station match. A 20-minute lifetime adds issue ages 15 through 19. We kept the original publication times and probabilities. Visibility estimates assume immediate access to local publications. We had no measurements of individual sessions or delivery delays.

| Station expiry | Uninterrupted v7 visible minutes | Mixed v6 and v7 visible minutes | Longest mixed-period gap |
|---|---:|---:|---:|
| 15 min | 968 / 975 (99.28%) | 13,118 / 15,210 (86.25%) | 57 min |
| 20 min | 973 / 975 (99.79%) | 13,680 / 15,210 (89.94%) | 52 min |
| 25 min | 973 / 975 (99.79%) | 14,220 / 15,210 (93.49%) | 47 min |
| 30 min | 973 / 975 (99.79%) | 14,611 / 15,210 (96.06%) | 42 min |

The windows overlap. The mixed period began on December 19 and included an isolated v7 issue before rollback. The uninterrupted period began after rollback and extended beyond the mixed period. Its first two minutes had no previous v7 forecast. Fresh visibility stayed at 72.62% in uninterrupted v7 and 67.06% in the mixed period.

In the mixed period, 30 minutes recovered 1,493 minutes relative to 15. Only five were wet, all provisional and associated with a v6 issue. The 20- and 25-minute settings recovered no wet minutes. A forecast that stayed visible under both policies had the same probability. An unavailable forecast had no score.

## Historical onset and clearing checks

We also simulated missing updates by comparing four consecutive station issues for the same target minute. Onset means dry 15 minutes earlier and wet at the target. Clearing means the reverse. These historical binary Brier scores use the five complete minute readings centered on each target under the earlier v2 protocol. Lower scores indicate smaller errors. They do not rank unified challengers under v3-peak3.

| Issue age | Finalized onset | Finalized clearing | Provisional v7 onset | Provisional v7 clearing |
|---|---:|---:|---:|---:|
| 10–14 min | .12562 | .15908 | .33263 | .07687 |
| 15–19 min | .08936 | .15593 | .28638 | .09243 |
| 20–24 min | .15437 | .14058 | .42053 | .07664 |
| 25–29 min | .20724 | .14291 | .41763 | .07820 |
| Target minutes per age band | 16 | 34 | 87 | 90 |

The finalized comparisons used [reconstructed station forecasts](../74-timeline/README.md) from two wet groups with transitions. The archived v7 comparisons covered one provisional group. Nearby minutes share readings. Ages 15–19 had the lowest onset error, while both older bands had lower clearing error than ages 15–19. These tests show how forecasts age. They cannot establish how often an extension helps during real interruptions.

A future change to 20 or 25 minutes would also require coordinating the [public worker](../../serving/public/worker.ts), [local server](../../serving/mobile.py) and [browser](../../serving/app.js). The browser currently assumes a response still eligible at minute 15 can remain visible until minute 30.
