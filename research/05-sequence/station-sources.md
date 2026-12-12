# Ground observations for Tel Aviv radar forecasts

## Working public feeds

The downloadable IMS station XML needs no key and costs nothing to retrieve. It covers the last six ten-minute observations per station. Download the whole file, parse it locally and deduplicate by station, measurement time and channel. IMS documents roughly 30 minutes of publication delay and preliminary quality control. Ten-minute rain is accumulated millimetres in the interval ending at the observation time. Ten-minute XML observations use fixed UTC+2 even in summer. The separate hourly XML file uses UTC. [Source and usage instructions](https://ims.gov.il/en/CurrentDataXML) · [Ten-minute XML download](https://ims.gov.il/sites/default/files/ims_data/xml_files/imslasthour.xml)

At 16:15 IST on 7 December 2026, the XML returned the following readings for 15:40 IST. Empty channels mean unavailable.

| Station | XML ID | Position | Rain (mm/10 min) | Wind speed (m/s) | Wind from (°) | Relative humidity (%) | Station pressure (hPa) |
|---|---:|---|---:|---:|---:|---:|---:|
| Tel Aviv Coast | 178 | 32.0580 N, 34.7588 E | 0 | 11.0 | 290 | 63 | unavailable |
| Bet Dagan | 54 | 32.0070 N, 34.8140 E | 0 | 5.7 | 272 | 54 | 1012.5 |
| Ashdod Port | 124 | 31.8342 N, 34.6374 E | 0 | 13.1 | 277 | 65 | unavailable |
| Hadera Port | 46 | 32.4730 N, 34.8820 E | 0.1 | 7.3 | 246 | 70 | unavailable |

The IMS interactive map also has a public JSON download. At 16:16 IST it contained 145 ten-minute timestamps across the preceding 24 hours. Its 16:00 coast observation was 0 mm, RH 62.94%, wind 9.87 m/s from 281.1°, gust 12.64 m/s and temperature 16.64 °C. Ashdod Port recorded 0.1 mm at 16:00. Its geography keys differ from the XML/API numbers. Coast is 83, Bet Dagan 26, Ashdod Port 86 and Hadera Port 19. The map payload was 16.9 MB uncompressed. It backs the website and IMS publishes no stability guarantee or numeric request quota on that page. Reuse one snapshot for all stations. [Live map](https://ims.gov.il/en/Realtimeandaccumulatedobservations) · [Map observations JSON](https://ims.gov.il/en/hourly_observations_full/) · [Map station directory](https://ims.gov.il/en/all_observation_stations_data/) · [Coast station metadata with API station ID 178](https://ims.gov.il/en/station_data/183)

## Historical access

IMS provides a documented station history API with ten-minute channel data and one-minute rainfall where available. The anonymous station-directory request returned HTTP 401. Access requires sending the signed terms to ims@ims.gov.il for an APIToken. IMS describes public access to its observation data at no cost. The API instructions publish no per-call fee. Read station metadata to select the channel numbers, which differ between stations. The documentation warns that an apparent summer UTC+3 offset in the station API may represent winter UTC+2 wall time. The public database also offers date, station and channel filters and CSV, JSON or spreadsheet export. [API instructions](https://ims.gov.il/en/ObservationDataAPI) · [Station API guide](https://ims.gov.il/sites/default/files/2023-01/API_Explanation_en.pdf) · [Coast latest API endpoint](https://api.ims.gov.il/v1/envista/stations/178/data/latest) · [IMS public data mission](https://ims.gov.il/he/about) · [Historical data browser](https://ims.gov.il/en/data_gov)

## Evaluation design

Begin with gauge verification. Compare the radar pixels at the coast station against a positive ten-minute gauge accumulation over the same interval. A single radar snapshot samples an instant. Aggregate matching scan intervals before counting mismatches. Keep this outcome distinct from the house pixel or a manual observation at home.

For forecasts, record both observation time and first successful arrival time. A feature may use a station reading only after its actual arrival. Lag the inputs conservatively in historical replay where release logs are unavailable. Compare radar-only with radar plus coastal wind, recent rain, humidity and Bet Dagan pressure tendency on common forecast starts. Assess added value independently by lead. Surface wind and humidity need empirical testing as predictors of moving rain aloft. Store missing station channels as missing. A network error, unsupported time or empty pressure reading cannot stand for zero rainfall.
