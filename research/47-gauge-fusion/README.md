# Multi-station binary rain forecasts

[Results](RESULTS.md) · [Protocol](PROTOCOL.md) · [Paired scores](scores.json) · [Frozen Coast adjustment](coast-correction-fit.json)

## Formulation

Let each example specify an issue time, a forecast lead and a target location. Predict the probability of rain at that location conditioned on the radar and other weather inputs, plus the subset of gauge histories available by issue time. A gauge's future reading can verify the prediction even when its past readings were used as inputs. The target always belongs to its own location and observation interval.

During training, 45% of issue times expose all available stations, 35% remove the local station, and 20% independently remove each station with probability 0.35. The mask follows a station across its rain and weather channels and stays fixed across forecast leads. At inference the full mode passes all eligible inputs. Separate tests hide a known station at issue time, exclude a station throughout training and evaluation, or transfer to an additional network. Predictors include lead, latitude and longitude. Boosted trees use missing values directly. Linear models use a missingness indicator and standardized inputs.

This adapts the station masking and held-out location evaluation from MetNet-3. Google applied station densification to sparse station variables and used dense radar-derived precipitation targets. Here we train point rain probabilities against gauges. Leave-one-gauge-out verification is also established in rainfall research. [Google Research on MetNet-3](https://research.google/blog/metnet-3-a-state-of-the-art-neural-weather-model-available-in-google-products/) · [Radar/gauge cross-validation study](https://doi.org/10.1029/2020WR027899)

## Sources actually used

| Source | Role and clock |
|---|---|
| IMS Tel Aviv Coast and Hakfar Hayarok | Native one-minute observations at Coast and five-minute observations at Kfar form complete ten-minute labels. Delayed history supplies inputs. Kfar historical rain and surface weather use public station code 275 on the IMS website. [IMS station observation data](https://ims.gov.il/en/ObservationDataAPI) |
| IMS historic and municipal gauges | Bet Dagan, Ashdod Port and Hadera Port supply ten-minute history. The rolling observations map adds 12 local gauges for a short geographic transfer test. Coast and Kfar map IDs refer to the same physical stations as the historic feeds and are excluded from the external count. The frozen city snapshot includes coordinates, intervals and instrument names. [IMS observation map](https://ims.gov.il/en/Realtimeandaccumulatedobservations) · [Ten-minute feed description](https://ims.gov.il/en/CurrentDataXML) |
| Personal weather stations | Daily displayed cumulative precipitation at IGIVAT1, IHERZL11 and ITELAV7. Use consecutive 15-minute differences within each day. Never bridge resets or missing readings. Only the short sample from Dec 6–8 was available for this study. A fourth candidate, IRAMAT39, showed an all-zero Dec 6 trace and was omitted pending independent checking. Each accepted station contributes only when its own readings are available. [Givatayim station](https://www.wunderground.com/dashboard/pws/IGIVAT1) · [Herzliya station](https://www.wunderground.com/dashboard/pws/IHERZL11) · [Tel Aviv station](https://www.wunderground.com/dashboard/pws/ITELAV7) |
| IMS radar | Public categorical PNGs. Extract echo fraction, intensity rank, near-field and upwind sector summaries and changes in two scans ten minutes apart. The latest scan is at least ten minutes old. Reject conflicting file copies and incompatible images. The expanded archive supplied 52,567 usable timestamps. [Radar products](https://ims.gov.il/en/node/179) |
| Surface meteorology | Relative humidity, wind, pressure, temperature and pressure change at visible stations. Gauge history and surface observations use a 30-minute publication allowance. [IMS parameters](https://ims.gov.il/en/ObservationDataAPI) |
| Airport and upper air | LLBG METAR visibility, humidity, wind and explicit weather codes. Use a 20-minute reporting allowance and require the observation age on that delayed clock to be at most 100 minutes. Bet Dagan sounding predictors use a 210-minute allowance, with a maximum total age of 22 hours at nominal lag. [Iowa Environmental Mesonet airport archive](https://mesonet.agron.iastate.edu/request/download.phtml) · [Project upper-air source](../06-fusion/air/signals.py) |
| Meteosat infrared imagery | Existing verified scan-time archive. Sample normalized 10.5 μm image brightness at each site and its change from the preceding half-hour. Use a 30-minute delay and a bounded half-hour image window. [Satellite acquisition and verification](../46-multisource/satellite-notes.md) |
| Day-ahead GFS forecasts | Onshore and offshore points, hourly precipitation, humidity, wind, CAPE and low cloud. Use the forecast made roughly 24 hours before the valid time for the target hour. Source attribution: NOAA GFS, distributed by Open-Meteo. [Open-Meteo previous runs](https://open-meteo.com/en/docs/previous-runs-api) |

**Visual labels.** BeachCam lists Hilton and Aviv Beach in Tel Aviv and Herzliya South. WaveHub advertises 72 hours of replay and specifies personal use for exported clips. I did not verify a reusable timestamped training archive spanning the study dates for those sites or for street cameras in Givatayim or Ramat Gan. An annotated clip could supply a separate timestamped observation of visible falling rain. A wet road alone cannot date rainfall within the scoring window. Independent home observations remain a separate, sparse verification stream. [BeachCam](https://beachcam.co.il/en/index.html) · [WaveHub replay](https://www.wavehub.co.il/en) · [WaveHub terms](https://www.wavehub.co.il/en/terms) · [Home verification](../44-spatial/HOME.md)

**Microwave links.** ISRaCML documents Israeli cellular microwave-link observations and collocated IMS gauge validation. The released study period is in 2017. Another study used Rehovot commercial links and reports that its records are private. Neither supplied concurrent 2025–26 observations for this replay. [ISRaCML project](https://indico.kit.edu/event/4624/contributions/19638/) · [Study period](https://indico.kit.edu/event/4624/contributions/19638/attachments/9369/15842/Matan_Antebi_Poster.pdf) · [Rehovot data availability](https://doi.org/10.1029/2023EF003718)

## Repeat the experiment

Run in the research worktree with the locked project environment. The assembled panel, trained station models, predictions and interactive chart live in the worktree-local `.radar-week/47/`. The portable Coast correction parameters, municipal snapshot, source code, selection locks and aggregate scores are tracked. Raw personal-station records and rolling radar archives are local inputs. A fresh checkout alone does not contain them. [Fingerprint manifest](fingerprints.json)

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
r=research/47-gauge-fusion
run47() { uv run --locked --with scikit-learn==1.7.2 python "$@"; }
for station in pooled coast kfar dagan ashdod hadera; do
  run47 "$r/experiment.py" "$station" select
  run47 "$r/experiment.py" "$station" confirm
  run47 "$r/experiment.py" "$station" spring
done
run47 "$r/experiment.py" pooled select --width 15
run47 "$r/experiment.py" pooled confirm --width 15
run47 "$r/results.py"
run47 "$r/donor_pair.py"
run47 "$r/incumbent.py" /tmp/weather46-normal.npz
run47 "$r/correction.py" /tmp/weather46-normal.npz
run47 "$r/dry_risk.py" /tmp/weather46-normal.npz
run47 -m unittest discover -s "$r"
uv run --locked --with plotly==6.3.0 python "$r/chart.py"
~~~

For one historical inference, the standard entry point enables all available sources. The CLI reports the observed feature families. The optional Coast adjustment accepts the existing reference's wet probability at an issue satisfying the reference's active gate. It returns an additional binary probability. This is a research replay entry point.

~~~sh
run47 "$r/replay.py" kfar 2026-12-01T09:00:00+02:00 30
~~~

To reconstruct the local panel, set `archive` to the original weather research checkout with the existing timestamped PNGs, phase 46 station and verified satellite packets and phase 06 airport/sounding archives. The following commands reuse completed files. Acquisition uses three simultaneous monthly requests, bounded curl retries and atomic packet renames. Rolling observations and recent radar may expire. Preserve the frozen snapshot and study-time receipts for exact reconstruction. The radar scan summary reads all available copies of each timestamp and computes features for all sites in one pass. Missing and stale observations become missing features.

~~~sh
uv run --locked python "$r/sources.py" --archive "$archive"
uv run --locked python "$r/pws_sample.py"
uv run --locked python "$r/radar_panel.py" "$archive"
uv run --locked python "$r/panel.py" "$archive"
~~~

The study used additional Dec 7–9 radar frames under `.radar-week/47/scans`. The optional `supplement.py` records the rolling municipal revision and obtains those archived frames. It requires the two original snapshots in the local cache. With the frozen municipal table and cached radar, that step is unnecessary. A second build reproduced the panel fingerprint, and refitting all 23 pooled ten-minute arms reproduced their February scores and choices exactly. Replaying the stored correction coefficients reproduced the aggregate loss across all 4,790 paired active Coast issues. The paired Coast reference file is produced by [the existing phase 46 replay](../46-multisource/README.md). Official station observations use fixed UTC+2. Radar filenames use Israel civil time. Airport and numerical forecasts use UTC. Personal-station times are December local time.

Training, tuning and verification use distinct outcome periods. The first 210 minutes of each split and the final overlapping verification windows are excluded. Preissued forecasts and sufficiently fresh archived observations can provide prior context. Real-time replication requires receipt timestamps for each source and an unchanged active-weather gate.
