# Prospective field checks

## Regional station time-window control

The 06:15 issue needs measurements through 05:20 local. This independent query requests through 06:01 and keeps 04:30–05:20 only. Verification timing is independent of the immutable issued predictions. Times in the source rows are fixed UTC+2.


The original 06:15 gauge forecast for 06:30 was saved at 06:14:36. It gave 0.75% for the original backup and 1.09% for the improved local and regional versions. Both regional stations supplied only four of six observations under the old query. At Bet Dagan, the paired wider request received before issue recovered all six observations including the 05:20 wind. The older request actually forwarded only through 05:01 upstream. Advancing the public query stop from 05:21 to 06:01 advanced the upstream stop by an hour. Readings after the model cutoff were discarded. Ashdod timed out in the direct control; the next capture recovered the six historical readings for both stations. Its receipt was after the earlier issue. Existing issued forecasts stay immutable.

The research client now requests a stop at the first whole hour at or after the regional cutoff, plus one minute. Its existing local filter still excludes any input later than the designated 55-minute delay. The coastal minute endpoint preserves minute precision and needs no change. Five regression tests passed, including forward bounds, clipping later rain and wind, and frozen model parity. The previous missing regional inputs cannot establish a reporting delay. Historical model scores use complete archive queries; this changes the interpretation of live availability.

For the 06:25 research issue (06:40 target), the repaired query obtained all six observations for each regional station and the cutoff wind. The coastal history contained 55/60 required recent minutes, resulting in status **missing coastal history**. No imputation was used. As of 06:17, the field verifier still had 48 checked radar forecasts across 31 target minutes, three wet, including 12 distinct +15 forecasts.

## How long do coastal labels take to appear?

For each previously issued radar target, I compared 33 checksum-verified coastal query responses available through 06:17. I kept responses received after target time whose actual upstream range strictly enclosed the target. Of 40 distinct forecast minutes, 9 were absent from at least one response before appearing explicitly in another. 22 were present in the first overlapping query and 3 remained absent. The remaining targets had no eligible response yet. Different request windows can have different caches. These bounds describe this client and this night.

| Target local | Last absent (minutes after target) | First present (minutes after target) |
|---|---:|---:|
| 03:20 | 23.6 | 53.6 |
| 04:20 | 23.6 | 27.3 |
| 04:50 | 23.6 | 25.1 |
| 05:00 | 20.1 | 43.7 |
| 05:20 | 23.7 | 38.1 |
| 05:30 | 17.9 | 28.1 |
| 05:35 | 12.9 | 28.8 |
| 05:40 | 7.9 | 23.8 |
| 05:45 | 2.9 | 18.8 |

Pending targets with the delay of the most recent eligible missing observation: 05:50 (27.0 min), 05:55 (18.9 min), 06:00 (13.9 min).

I queried two already-past, overlapping coastal intervals together at about 06:20 to check whether the 05:50 reading was present in a broader interval with a different request URL.


Both short and broad coastal queries later returned explicit zeros for 05:49 and 05:50. Only the broader request covered 05:55 and that minute also verified dry. The 05:50 minute was absent as late as 27.0 minutes after measurement and was returned by 06:20.

At **06:20:17**, four minutes and 42 seconds before the 06:25 issue, the separately recorded availability check recovered all five missing coastal minutes. It reused the previously captured regional responses, included only measurements through 05:30 from those reports, and ran the same frozen models. The Ashdod signal activated. For the single gauge minute ending at **06:40**, the original backup gave **0.75%**, the improved coastal model **1.09%**, and the improved regional model **3.57%**. This is the first live disagreement between the latter two in this study. The earlier unsuccessful attempt is unchanged. Seven passing tests cover a late coastal recovery, exclusion of information after the cutoff, preservation of original evidence, and separate scoring of early and late forecasts. When the outcome arrives, each dated forecast receives its own Brier error for the same observed minute. An empty initial prediction remains unscored. [Paired issues and separately timestamped checks](../24-stations/joint-live.json)

## Source receipts

<details>
<summary>Regional time-window intervention</summary>

```json
[
  {
    "sid": "124",
    "receipt": "2026-12-08T04:15:04.317113+00:00",
    "status": 28,
    "error": "curl: (28) Connection timed out after 12011 milliseconds\n",
    "url": "https://ims.gov.il/en/envista_station_all_data_time_range/124/Rain/202612080430/202612080601/1/W/C/M/W"
  },
  {
    "sid": "54",
    "receipt": "2026-12-08T04:14:52.960377+00:00",
    "status": 0,
    "error": "",
    "url": "https://ims.gov.il/en/envista_station_all_data_time_range/54/Rain&WD&WS/202612080430/202612080601/1/W/C/M/W",
    "sha256": "39371445618a8df267c6cdfe60527f705db4e3fbd8638a6a5da559922e43d4db",
    "upstream": "https://api.ims.gov.il/v1/envista/stations/54/data?from=2026/12/08T04:00:00&to=2026/12/08T06:01:00",
    "rows": [
      {
        "date_for_sort": "202612080430",
        "date": "08/12/2026 04:30",
        "sid": "54",
        "sname": "Bet Dagan",
        "Rain": 0.1,
        "WS": 4,
        "WD": 303
      },
      {
        "date_for_sort": "202612080440",
        "date": "08/12/2026 04:40",
        "sid": "54",
        "sname": "Bet Dagan",
        "Rain": 0,
        "WS": 5.7,
        "WD": 320
      },
      {
        "date_for_sort": "202612080450",
        "date": "08/12/2026 04:50",
        "sid": "54",
        "sname": "Bet Dagan",
        "Rain": 0,
        "WS": 6.2,
        "WD": 315
      },
      {
        "date_for_sort": "202612080500",
        "date": "08/12/2026 05:00",
        "sid": "54",
        "sname": "Bet Dagan",
        "Rain": 0,
        "WS": 7,
        "WD": 318
      },
      {
        "date_for_sort": "202612080510",
        "date": "08/12/2026 05:10",
        "sid": "54",
        "sname": "Bet Dagan",
        "Rain": 0,
        "WS": 7.7,
        "WD": 320
      },
      {
        "date_for_sort": "202612080520",
        "date": "08/12/2026 05:20",
        "sid": "54",
        "sname": "Bet Dagan",
        "Rain": 0,
        "WS": 8.4,
        "WD": 318
      }
    ]
  }
]
```

</details>

<details>
<summary>Coastal interval and publication check</summary>

```json
[
  {
    "url": "https://ims.gov.il/en/envista_station_data_time_range/299/Rain_1_min/202612080549/202612080551/1/W/C/M/W",
    "receipt": "2026-12-08T04:20:02.594418+00:00",
    "status": 0,
    "sha256": "519678d6c6b28a9af678265ce5bfca9911b7cd6d77fc8c3de7f9f2b2e715d7fb",
    "upstream": "https://api.ims.gov.il/v1/envista/stations/299/data?from=2026/12/08T05:49:00&to=2026/12/08T05:51:00",
    "rows": [
      {
        "orig_winter_date": "2026-12-08T05:49:00+02:00",
        "sid": "299",
        "sname": "Tel Aviv Coast_1m",
        "date": "08/12/2026 05:49",
        "Rain_1_min": 0
      },
      {
        "orig_winter_date": "2026-12-08T05:50:00+02:00",
        "sid": "299",
        "sname": "Tel Aviv Coast_1m",
        "date": "08/12/2026 05:50",
        "Rain_1_min": 0
      }
    ]
  },
  {
    "url": "https://ims.gov.il/en/envista_station_data_time_range/299/Rain_1_min/202612080549/202612080601/1/W/C/M/W",
    "receipt": "2026-12-08T04:20:02.595123+00:00",
    "status": 0,
    "sha256": "df56528d537d0a653769bf0b67a583730ef6317529308e57305bf660ef2a3015",
    "upstream": "https://api.ims.gov.il/v1/envista/stations/299/data?from=2026/12/08T05:49:00&to=2026/12/08T06:01:00",
    "rows": [
      {
        "orig_winter_date": "2026-12-08T05:49:00+02:00",
        "sid": "299",
        "sname": "Tel Aviv Coast_1m",
        "date": "08/12/2026 05:49",
        "Rain_1_min": 0
      },
      {
        "orig_winter_date": "2026-12-08T05:50:00+02:00",
        "sid": "299",
        "sname": "Tel Aviv Coast_1m",
        "date": "08/12/2026 05:50",
        "Rain_1_min": 0
      },
      {
        "orig_winter_date": "2026-12-08T05:51:00+02:00",
        "sid": "299",
        "sname": "Tel Aviv Coast_1m",
        "date": "08/12/2026 05:51",
        "Rain_1_min": 0
      },
      {
        "orig_winter_date": "2026-12-08T05:52:00+02:00",
        "sid": "299",
        "sname": "Tel Aviv Coast_1m",
        "date": "08/12/2026 05:52",
        "Rain_1_min": 0
      },
      {
        "orig_winter_date": "2026-12-08T05:53:00+02:00",
        "sid": "299",
        "sname": "Tel Aviv Coast_1m",
        "date": "08/12/2026 05:53",
        "Rain_1_min": 0
      },
      {
        "orig_winter_date": "2026-12-08T05:54:00+02:00",
        "sid": "299",
        "sname": "Tel Aviv Coast_1m",
        "date": "08/12/2026 05:54",
        "Rain_1_min": 0
      },
      {
        "orig_winter_date": "2026-12-08T05:55:00+02:00",
        "sid": "299",
        "sname": "Tel Aviv Coast_1m",
        "date": "08/12/2026 05:55",
        "Rain_1_min": 0
      }
    ]
  }
]
```

</details>


At 06:21, 53 radar forecasts had exact observations across 33 distinct minutes, of which 3 were wet. The first one-hour prospective scale adjustment pair verified for 05:50. Both versions gave 0.78%, with a dry outcome; it adds coverage but no evidence about the adjustment.
