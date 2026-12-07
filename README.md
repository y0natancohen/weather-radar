# IMS rain radar logger

Run `uv run rain.py` to log a check every five minutes until stopped. The client uses system curl and the public [Israel Meteorological Service radar index](https://ims.gov.il/he/radar_satellite). Save your location locally in `.location.json` beside the script with numeric latitude and longitude fields. The location is only used on this computer.

Each row in `rain.log` includes Jerusalem local check time, IMS scan time, whether the overlay shows a rain echo in the home pixel, and approximate straight-line distance to the nearest detected pixel center. A transparent pixel means no displayed echo. Radar may miss rain at ground level. The entire IMSRadar image is searched. Scans older than 15 minutes and unavailable frames produce unknown readings. During a network failure the next scheduled check retries.

    uv run rain.py --checks 1
    uv run rain.py --observe rain
    uv run rain.py --observe dry
    tail -f rain.log

The observe commands append manual ground observations without querying IMS. To run the tests, use `uv run --with numpy --with pillow python -m unittest -v`.
