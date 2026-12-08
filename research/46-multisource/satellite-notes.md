# Infrared satellite pilot

The EUMETSAT archive advertises Meteosat-12 FCI 10.5 μm infrared imagery every ten minutes beginning 23 September 2024. Its public WMS renders brightness values. A value of 0.7 represents a grayscale pixel value divided by 255. It has no physical temperature or rain-rate unit. This experiment uses the complete Coast gauge peak window for its target. [Existing source study](../06-fusion/satellite/REPORT.md)

## Acquisition and time

From the phase 43 issue calendars, select a half-hour pilot window every six hours on the UTC clock. Include previously sampled IR time pairs that overlap those calendars. Expand both evaluation calendars to an hourly clock before looking at model scores. The original six-hour acquisition could at best match only 7, 5 and 2 wet active February rows at the three leads. This expansion selects the same clock on every date. Sampling uses no rainfall labels. Each eligible issue uses a pair of nominal scan times exactly 30 minutes apart. The newer image is 30–55 minutes old on the five-minute issue clock. With one extra ten-minute reporting interval of delay, it is 40–65 minutes old. Missing pairs stay unknown.

The WMS accepts an explicit TIME but may respond with its nearest available scan. The downloader checks the HTTP Warning header for the actual scan time and discards responses without the requested timestamp. It verifies the PNG dimensions before saving. Older cached images without scan-time receipts are requested again. Historical publication timestamps are unavailable, so both delay assumptions remain simulated. Each acquisition job uses four concurrent requests. The evaluation expansion ran as a disjoint job alongside the original acquisition, within the advertised eight-request connection limit. A denial or rate-limit response stops acquisition.

## Inputs

The fixed-location model uses the local 3 × 3 pixel mean brightness and its 30-minute change. The path model projects the Coast point backward from each forecast's target time to the two satellite scans using causal radar motion in pixels per five minutes. It computes upstream brightness and its change from the two projected patches. Zero radar velocity gives identical fixed and moving features. At least five of nine patch pixels must be fully opaque in each image for a valid trend. A trajectory exiting the image is unknown. Features include image age and the smaller local valid-pixel fraction across the pair.

Use `uv run --locked python research/46-multisource/satellite.py --hours 6` to acquire the pilot. Local verified frames are cached below the ignored radar cache. Source availability is measured per split and lead before scoring. The comparison on paired available timestamps measures the value of this pilot's imagery; the whole-calendar comparison also measures the impact of sparse availability. The sparse pilot does not establish the potential score of a continuously sampled satellite feed.

## Frozen acquisition and coverage

Both batches requested 3,730 unique timestamps and yielded 3,614 PNGs with exact-time headers. Five requests returned an unverified time, 68 returned a non-PNG body, 42 failed in transport and one returned HTTP 503. Missing scans remain unknown. The first-received clock for these replays is simulated.

| Split | Lead | Active rows | Fixed IR rows / wet / storms | Moving IR rows / wet / storms |
|---|---:|---:|---:|---:|
| train | +15 | 8040 | 881 / 141 / 20 | 840 / 136 / 19 |
| train | +30 | 8211 | 903 / 138 / 23 | 838 / 133 / 23 |
| train | +60 | 8412 | 939 / 134 / 20 | 813 / 130 / 20 |
| selection | +15 | 839 | 765 / 75 / 6 | 741 / 75 / 6 |
| selection | +30 | 944 | 867 / 70 / 6 | 812 / 67 / 6 |
| selection | +60 | 1074 | 993 / 62 / 6 | 835 / 58 / 6 |
| confirmation | +15 | 1570 | 1505 / 400 / 5 | 1476 / 398 / 4 |
| confirmation | +30 | 1595 | 1528 / 400 / 4 | 1505 / 400 / 4 |
| confirmation | +60 | 1625 | 1555 / 400 / 4 | 1423 / 374 / 4 |

Hourly evaluation acquisition requests pairs spaced 30 minutes apart. Consecutive hourly pairs therefore reconstruct eligible rolling pairs on both half hours, except where a scan is missing. This explains the high coverage on the evaluation calendars. Training uses the sparser pilot and existing archived pairs.

Verified inventory SHA-256: `c6d95fed4320d818e87416e56b7fc4c404f64992eb218ff77922519ab28f94dd` (ordered epoch, space, PNG SHA-256, newline). Wet storm counts cover verified wet rows at the Coast gauge.
