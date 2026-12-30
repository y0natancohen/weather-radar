# Archived Coast inputs before December 9

**No unused issue passes both the original collection clock and all archived auxiliary checks.** Of 3,389 unused issues in the evaluation window with all three labels, the 397 with complete auxiliary inputs are exactly the indexed issues without a collection clock. All 1,253 clocked issues lack at least one input.

Counts below show issues passing each check. December 6–8 starts at 21:10 UTC on December 6, immediately after the last benchmark issue. The two station checks have identical passing keys in these groups. GFS covers the four archived forecast fields per point. Cloud is the separate native low-cloud field at both points.

| Issues | Total | Coast minutes | Station histories and surface | Airport | Sounding | Infrared | GFS | Cloud | All inputs here |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Benchmark control | 561 | 561 | 561 | 561 | 561 | 561 | 561 | 561 | 561 |
| Unused | 3,389 | 3,382 | 3,169 | 1,167 | 1,348 | 2,367 | 3,389 | 1,192 | 397 |
| Unused with clock | 1,253 | 1,253 | 1,253 | 235 | 660 | 956 | 1,253 | 561 | 0 |
| December 6–8 | 589 | 582 | 510 | 122 | 155 | 4 | 589 | 10 | 0 |
| December 6–8 with clock | 160 | 160 | 160 | 12 | 155 | 4 | 160 | 10 | 0 |

Among the 160 clocked December issues, 133 lack airport, infrared and cloud. Twelve lack infrared and cloud. Six lack airport and infrared. Five lack airport, sounding, infrared and cloud. Four lack only the airport indicator. Those four issues from 21:10 through 21:25 UTC share the December 6 20:50 UTC airport report. Its decoded weather code is `M`. The archive lacks a raw report to check for observed CAVOK. The earlier 20:20 rain report was superseded.

## What could be recovered

Across the 1,253 clocked issues, 458 lack only the weather indicator. Of those, 390 map to 81 December reports without raw METAR text. A raw archive could resolve some if observed CAVOK is explicit. The other 68 map to 27 November reports whose raw observations fail that check. The decoded station cache adds no recoveries. Missing weather does not establish dry conditions.

Another 28 issues lack only soundings and eight lack only infrared. The former map to four nominal launch times and the latter to three missing tiles. Each recovery still needs source validation and the original eligibility checks. The consolidated gauge history covers all seven gaps in the older Coast packet. All seven lack a collection clock and additional inputs.

## Method and reproduction

[The audit](auxiliary_audit.py) verifies the history digest, excludes matched, regional and Coast keys, and applies the original evaluation boundaries. It reconstructs every non-radar observation and derived value stored in all 561 checksum-verified benchmark snapshots, including raw station records, gauge rates, airport and launch times, infrared file hashes and the merged forecast vectors. All matched exactly. The audit leaves radar and labels out of the input reconstruction.

The checks apply the [snapshot builder](../coast-benchmark/sensor_archive.py) rules. Coast requires every minute from issue minus 79 through minus 20. Five stations need all four rain rates at minus 30 and the required surface observations at the preceding ten-minute boundary, including pressure one hour earlier. The panel uses the report available at minus 20, aged at most 120 minutes at issue. The latest archived launch at least 210 minutes old must be at most 1,320 minutes old with usable near-850 hPa data. Both half-hour infrared tiles ending at or before minus 30 need verified pixels. Each lead uses its UTC target hour rounded down.

For unindexed keys the audit tests the research panel unless the builder admitted a recovered folder. These checks measure reconstructibility from the builder's source pool. The separate seasonal probe on April 2 at 18:00 UTC failed its own METAR check before folder admission. The April 9 probe at 18:00 UTC passed that stage and failed the sounding check.

Run offline from the repository root with logical paths to the private archives and an existing output directory.

```sh
uv run --locked --offline python research/coast-history/auxiliary_audit.py \
  --history "$HISTORY" --benchmark "$V2" --coverage "$FULL_INPUT_COVERAGE" \
  --raw "$RAW_ROOT" --cache "$PHASE_47_48_CACHE" --stations "$PHASE_47_STATIONS" \
  --output "$OUT/keys.csv"
```

The cache contains `47/panel.npz` and the Phase 48 gauge packet. The station directory contains monthly surface, Kfar and decoded airport archives. The private CSV records one row per UTC issue, group, clock, index membership, admitted folder, binary source checks, any additional airport recovery and the missing checks joined with `|`.

## Earlier training-period candidates

Run the same command with `--training` and a separate output path. This selects the 834 unused calendar keys with issue plus 65 minutes before April 1, 2026. Historical training used the three future targets. The consolidated history supplies all three at 823 keys. Only 821 also have Now. The audit keeps all 834 to measure input availability. It applies no evaluation collection-clock requirement to training. For dates before the airport panel starts, it checks the latest raw report between 120 and 20 minutes before issue using the monthly extension rule.

Of those 834, 803 have complete Coast histories, 528 have all station rain rates, 607 have surface inputs, 345 have airport observations, 498 have soundings, 43 have infrared, 799 have the four forecast fields and 141 have native low cloud. Thirteen pass all auxiliary checks. Another 44 lack only infrared, 12 lack only airport data, one lacks only Coast history and one lacks only station rain rates.

All 13 have dry centered five-minute outcomes at all three future leads. The original coverage inventory also required gauge observations from four minutes before through five minutes after each target. Twelve pass this wider availability check. December 23, 2024 at 04:05 UTC fails it at +30. The audit keeps that historical filter separate from the centered label calculation.

None of the 13 appears in the full-input index. The unchanged builder starts with that index and gives no new training assignments. The replay tests whether the underlying [snapshot and target code](../coast-benchmark/build.py) can process these keys when supplied with the newer history. It reads the four scans per issue from the digest-checked archive, verifies each PNG hash, computes the projection, reconstructs the full input snapshot and checks the future targets against the history. It uses temporary images and writes no training snapshots to the benchmark.

**All 13 snapshots serialized successfully and all 39 future labels matched.** They use 34 distinct scans, 27 from Phase 62 and seven from the IMS recovery. Each quartet needs one of those seven recoveries. No issue occurs in the Phase 32 projection pairs at scan age ten minutes and lead +15. Ten issues use the existing airport panel and three use the monthly rule before the panel begins. This demonstrates technical replay with the expanded archive. It does not establish original sampling eligibility or confirm receipt at issue time.
