# Forward comparison at Tel Aviv Coast

The existing phone forecast stays in service. This separate collector records the ten-minute peak finalist and the echo-strength challenger every five minutes. It compares +15, +30 and +60 minute forecasts with the Coast gauge. At +60 it also records two experimental motion variants and verifies nine spatial predictions against a later radar scan.

The [trial protocol](PROTOCOL.md) defines which dates and observations count. The [historical results](MOTION.md) explain why neither one-hour round produced a replacement. The [complete first-round scores](motion-results.json) and [second-round scores](round2-results.json) include unsuccessful configurations.

On a logged-in Mac, run `uv run --locked python research/45-forward60/install.py` from the repository root. The installer freezes the acquisition code and model parameters and installs separate forecast and verification services. The Mac needs to be awake and online to issue a forecast. Missed forecasts remain missing. Verification retries missing observations. The gauge verifies its own location and the radar verifies the grid.

Use `uv run --locked python research/45-forward60/service.py status` to read paired scores, warm-up counts and trial counts. Forecast records and service logs live in the user's Library/Application Support/WeatherRadarPeak directory. December 8 is warm-up. The prospective scoring period runs from December 9 through February 28, Israel time.
