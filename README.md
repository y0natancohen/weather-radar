# IMS rain radar logger

Run `uv run rain.py` to log a check every five minutes until stopped. The client uses system curl and the public [Israel Meteorological Service radar index](https://ims.gov.il/he/radar_satellite). Save your location locally in `.location.json` beside the script with numeric latitude and longitude fields. The location is only used on this computer.

Each row in `rain.log` includes Jerusalem local check time, IMS scan time, whether the overlay shows a rain echo in the home pixel, and approximate straight-line distance to the nearest detected pixel center. A transparent pixel means no displayed echo. Radar may miss rain at ground level. The entire IMSRadar image is searched. Scans older than 15 minutes and unavailable frames produce unknown readings. During a network failure the next scheduled check retries.

    uv run rain.py --checks 1
    uv run rain.py --observe rain
    uv run rain.py --observe dry
    tail -f rain.log

The observe commands append manual ground observations without querying IMS. To run the tests, use `uv run --with numpy --with pillow python -m unittest -v`.

## Replay a week

The replay compares stationary echoes, one translation for the full input area, OpenCV Farnebäck flow and pySTEPS Lucas–Kanade flow. It uses three consecutive five-minute scan times before issuing a forecast. Each method sees a roughly 200 km square around central Tel Aviv. The score covers the central 66 × 66 pixels, about 40 km across. The response is a visible radar echo. Local coverage gaps and ground-level precipitation can differ from that response.

    python3 collect_radar.py .radar-week 2026-11-30T12:20 2026-12-07T12:15
    uv run evaluate.py .radar-week 2026-11-30T12:20 2026-12-07T12:15 > .radar-week/scores.json

Rerun the collector to retry missing files. The evaluation timestamps are inclusive Jerusalem local scan times. The JSON groups scores by five-minute steps, so key 12 denotes one hour. CSI measures exact-pixel overlap across all rainy predictions and observations. FSS compares rain-covered fractions of roughly 5 km neighborhoods. Within-hour decisions use only dry starts with all twelve future scans present, and consecutive decisions can refer to the same onset. An onset is a dry-to-wet transition at the selected pixel. Lead time is measured from the scan timestamp. Archive download times cannot reconstruct delivery delays.

The evaluation uses Python 3.12 and pySTEPS 1.19, whose source build requires an OpenMP-capable compiler. Test the replay with the same dependencies as evaluate.py.
