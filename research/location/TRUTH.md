# Ground truth at the requested location

Only the Coast panel contains both wet and dry labels. A model can predict at all 3,844 grid cells. These archives cannot establish its accuracy at all those cells.

## Coverage

Each cell below counts complete forecast windows, with the number wet in parentheses. Train covers 1,333 issues and evaluation covers 561. A window needs five explicit minute increments from two minutes before the target through two minutes after it. The [inventory](inventory.json) includes station pixels, source digests, intensity classes, missing counts and observed storm groups.

| Split and station | Now | +15 | +30 | +60 | Distinct target times |
|---|---:|---:|---:|---:|---:|
| Train Coast | 1,330 (53) | 1,333 (51) | 1,333 (54) | 1,333 (39) | 4,141 |
| Train Bet Dagan | 9 (9) | 16 (16) | 12 (12) | 4 (4) | 26 |
| Train Kfar | 0 | 0 | 0 | 0 | 0 |
| Eval Coast | 561 (142) | 561 (137) | 561 (148) | 561 (151) | 921 |
| Eval Bet Dagan | 14 (14) | 13 (13) | 18 (18) | 15 (15) | 24 |
| Eval Kfar | 0 | 0 | 0 | 0 | 0 |

The 5,682 Coast future labels match the original binary targets exactly. Three training Now windows lack a minute. The Coast evaluation windows intersect four wet episodes. The benchmark splits episodes at six dry hours or a missing minute. Sparse stations fragment a single storm into many groups under this rule. Treat Bet Dagan's 18 evaluation groups as observed wet fragments. Its 60 scored rows reuse 24 target times. They cannot measure dry performance, alert precision or representative regional recall.

## Source checks

- The [IMS station catalog](https://ims.gov.il/en/envista_station_info) lists 191 channels grouped by station and sampling period, including 88 minute records. Many minute entries omit coordinates. Check names against the geolocated stations and [station sheets](../44-spatial/sites.py). Inside this grid the confirmed minute feeds are Tel Aviv Coast 299 and Bet Dagan 212. Hakfar Hayarok 275 reports five-minute totals. A single total cannot certify five explicit minutes.
- Coast uses the exact archive that created the benchmark labels. A [previous daily check](../41-gauge-audit/RESULTS.md) verified explicit zeros. Bet Dagan yielded 427 of 20,720 requested distinct train minutes and 550 of 4,605 evaluation minutes. Every available value was positive. The [alternate IMS table for November 29](https://ims.gov.il/en/envista_station_all_data_time_range/212/Rain_1_min/202611290000/202611300000/1/W/C/M/W) also returned only 28 positive rows. Missing readings stay unknown even if a coarser total might imply zero.
- The [IMS observation API](https://ims.gov.il/en/ObservationDataAPI) documents a fixed UTC+2 clock even when the returned suffix says +03:00. This parser applies that rule only to IMS winter timestamps. The only affected monthly packet had 15 readings on October 9, 2025, outside all scored windows. Replaying with the literal offsets left the counts unchanged.
- The [municipal panel](../47-gauge-fusion/RESULTS.md) covers 12 additional locations at ten-minute resolution on December 7–9. Its clock and calendar differ. The [personal-station study](../48-source-roles/e10.py) used 15-minute changes in cumulative totals at IGIVAT1, IHERZL11 and ITELAV7. Neither panel supplies explicit one-minute increments. Rain indications in METARs and street cameras also cannot verify local minute amounts.
- The [earlier public one-minute archive](https://ims.gov.il/en/oneMinuteRain) points to the IMS API for observations from December 2021 onward. I found no second downloadable in-grid station with complete wet and dry minutes covering this benchmark. [Tempest](https://weatherflow.github.io/Tempest/api/ws.html) supports minute reports, but [its API requires a token](https://weatherflow.github.io/Tempest/api/). No verified open historical panel from a local owner was available.

## Next priority

Seek a station logger export at Bet Dagan and one additional inland location, preferably Kfar or Givatayim. Require explicit zero increments, status or heartbeat, known units, clock, sensor identity and location. First check a dry day and a rain day against independently published totals. Reject gaps, duplicate conflicts, clock shifts and resets. If no historical export exists, collect the same fields prospectively with UTC observation and receipt times. Archive whole days including clear weather. Compare identical issues with the target station and all its aliases hidden from feature construction. Repeat with all eligible pre-issue readings. Keep native ten-minute municipal verification as a separate research target.

## Reproduction

Set `V2` to the registered `v2-centered` directory and `GAUGES` to the Phase 44 spatial gauge cache. The latter contains six `212-Rain_1_min-*.json.gz` packets. Keep the eleven monthly IMS responses under `.radar-week/gps/truth-212-YYYYMM.json`. The following optional command obtains missing monthly responses sequentially. If a request fails, resume after checking the response and any quota instructions. The replay requires the exact fingerprints in the inventory. Treat a revised source as a new dataset.

```sh
mkdir -p .radar-week/gps
uv run --locked python - <<'PY'
import json, sys, time
from urllib.request import urlopen
sys.path.insert(0, "research/location")
from ground_gps import OUT, station_packets

for path, start, end in station_packets(OUT, OUT):
    if path.suffix != ".json" or path.exists():
        continue
    time.sleep(3)
    url = f"https://ims.gov.il/en/envista_station_data_time_range/212/Rain_1_min/{start}/{end}/1/W/C/M/W"
    with urlopen(url, timeout=45) as response:
        data = response.read()
    if not isinstance(json.loads(data)["data"]["records"], list):
        raise ValueError("Invalid IMS packet")
    path.write_bytes(data)
PY
uv run --locked python research/location/ground_gps.py "$V2" "$GAUGES" > .radar-week/gps/truth-report.json
diff -u research/location/inventory.json .radar-week/gps/truth-report.json
uv run --locked python -m unittest discover -s research/location -p test_ground_gps.py
```

The replay makes no network requests. It replaces `.radar-week/gps/truth.npz` after validation. The archive contains ascending Unix issue seconds, a Boolean train mask, the benchmark digest, station names and absolute IMS pixels. Labels and storm IDs have axes issue, station, lead. Lead order is Now, +15, +30, +60. Both arrays use −1 for incomplete windows. Labels follow [the five-class contract](../rain_target.py). Storm IDs hold the first wet minute in Unix seconds or zero for dry windows. Use station and ID together.
