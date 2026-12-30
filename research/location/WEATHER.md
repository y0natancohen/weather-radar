# Weather inputs for location experiments

Use the verified `v2-centered` packets. The replay makes no provider requests. Set
`DATA` to the private benchmark directory, including the version. Keep the replay
artifacts local.

```sh
mkdir -p .radar-week/gps
uv run --locked python research/location/radar_gps.py "$DATA" .radar-week/gps/radar.npz
uv run --locked python research/location/packet_features.py "$DATA" .radar-week/gps
uv run --locked python -m unittest discover -s research/location -p test_weather_gps.py
```

`packet_features.py` reads the radar cache. It checks the benchmark
digest, pixel order, chronological issue list, feature names and velocity columns.
It checks all three unique benchmark leads per issue and verifies packet digests
and scan times before replacing `weather.npz`. A failed run preserves the last
complete cache. Rebuild both caches if the radar extraction changes.

The weather cache contains `issue` (Unix seconds), `pixels`, `benchmark`, `names`
and eight float64 arrays in issue, pixel, lead, feature order. The registered extract
has 1,894 issues, seven replay pixels, four leads and 28 weather features.
The replay pixels include points without a matching gauge. Only a location with
its own complete labels can contribute to a score.

| Array | Weather observations used |
| --- | --- |
| `normal` | All eligible sources |
| `coast`, `kfar`, `dagan`, `ashdod`, `hadera` | Exclude the named site before deriving every gauge feature |
| `all` | Exclude every gauge and associated surface measurement. Retain METAR and GFS |
| `delay` | Repeat source selection with an extra 25 minutes of gauge and surface latency |

## Per-pixel features

Call `weather_gps.extract(snapshot, pixels, motion, exclude=None, delay=0)` with
absolute integer IMS radar cells and east/south velocity in pixels per five minutes.
Each pixel has a velocity for Now, +15, +30 and +60 minutes. The function returns
one row per pixel and lead. `weather_gps.NAMES` defines column order. The caller
must restrict requests to the radar coverage grid.

* **Station rainfall.** The Coast minute series ends 20 minutes before issue.
  Use the latest five complete minutes. Other stations use a 30-minute embargo
  and their native interval of five minutes at Kfar or ten elsewhere. Read IMS
  dates at fixed UTC+02. Convert to mm/h and use log(1 + rate). A missing interval
  removes the site from the 30-minute rain history. Reject a missing required
  Coast minute. With delay 25, Coast ends at −45 and the latest eligible station
  time is −55, rounded back to the native observation clock. Both delay settings
  had five usable gauges in every frozen packet.
* **Spatial weighting.** Return nearest gauge rate, age in minutes and distance
  in pixels. Weight local rates, wet fractions and changes from the 30-minute
  log rate by exp(−age / 60) / (16 + squared pixel distance), normalized across
  eligible sites. For the upwind rate, trace the target back by velocity times
  (lead + observation age) / 5 and recompute the weights. No precalculated network
  summary or Dagan sounding enters the features.
* **Surface weather.** Use the same gauge weights renormalized over valid reports
  for relative humidity, its 30-minute change in percentage points and wind
  components in m/s. The Coast surface report follows the station embargo even
  though the Coast rainfall used for spatial weighting arrives earlier. Coverage
  is the fraction of five usable gauges. Separate flags indicate availability of
  wind and humidity. A provider dash marks an unavailable reading.
* **METAR.** The packet contains one LLBG report. Check the 20–120 minute age
  window and use humidity, visibility in statute miles, wind in knots, rain,
  observation age and availability. These fields are shared across the grid.
  The packet lacks the earlier report required to measure an airport trend.
* **GFS.** Interpolate hourly precipitation in mm, relative humidity, wind in
  km/h, CAPE in J/kg and low cloud percentage between the two forecast locations
  at 34.40°E and 34.78°E, clamping beyond either endpoint. Retain offshore rain.
  No north–south gradient is observable. Now uses the first archived forecast,
  the UTC hour containing +15. The signed hour offset gives forecast hour start
  minus target time in minutes. Equal valid hours must carry identical values.

The benchmark reconstructs observation lags. It cannot establish actual network
receipt or GFS publication times. For explicit outage experiments set both
`airport` and `airport_observed_utc` to null, or set `gfs` to null. Each disabled
group has zero availability and zero feature values. Absent required keys,
nonfinite observations, clock violations and inconsistent revisions raise errors.
