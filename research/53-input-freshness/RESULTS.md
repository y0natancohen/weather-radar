# Earlier inputs at the Coast forecast issue

**Decision: HOLD.** Across 640 scheduled five-minute issues, the collector never had either registered update at the issue boundary. The shortest receipt lag was 337 seconds for a radar scan and 905 seconds for a Coast gauge minute. The four scans ending five minutes before issue and the ten consecutive gauge minutes ending ten minutes before issue each had zero eligible issues.

The legacy four-scan schedule was present in the receipt ledger at 229 issues. A complete ten-minute gauge block ending twenty minutes before issue was present at 43. Even a single gauge minute strictly newer than twenty minutes was available at zero issue boundaries. Source collection ran between boundaries. Its minimum individual receipt lag therefore need not equal the observation age at the following issue.

From December 10 at 16:05 UTC through the December 12 snapshot at 21:22:04 UTC, the complete target windows totaled 633 at +15, 630 at +30 and 624 at +60. All were dry in the snapshot. Seven, ten and sixteen scheduled targets respectively were incomplete or still in the future. The study could estimate input availability. Candidate Brier scores, false alarms and misses remain unmeasured. These are ledger receipts. The direct production publisher also makes its own requests, so these counts do not measure its uptime or establish the earliest possible provider delivery.

The collector requests radar only through the scan five minutes before its current five-minute slot. This policy first requests the desired scan at or after the forecast boundary. Assess any earlier-polling policy on new receipts before attempting another model comparison.

To reproduce on a copy of the source ledger, run the command below with the database path in the environment. Its input digest covers the two selected sources through the fixed cutoff. The gauge windows use the latest revisions available at that cutoff.

~~~sh
python3 research/53-input-freshness/census.py "$SOURCE_DB" 1797110524
~~~

[Registration](PROTOCOL.md) · [Counted inputs and outcomes](scores.json) · [Collector schedule](../../serving/collect_sources.py)

[Reproduction script](REPLAY.md) · [Standalone evidence report](report.html)
