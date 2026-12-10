# Local champion inference

Run `python3 serving/champion.py` from a checkout of the reviewed release. The service uses Python 3.6 or later and the frozen parameter file in the repository. It listens on loopback port 8766. A GET to `/health` returns the model checksum. POST a projected, calibrated-model input named `growth` between 0 and 1 to receive five class probabilities summing to one. The units are fractions. Use the +15-minute radar feature returned by the [paired live forecaster](../research/38-forward/live_inputs.py). The HTTP service accepts a prepared feature; radar download, motion estimation and gauge collection run separately.

```sh
curl --fail http://127.0.0.1:8766/health
curl --fail -H 'Content-Type: application/json' -d '{"growth":0.1}' http://127.0.0.1:8766/predict
```

## Official Coast rain probability

POST prepared inputs to `/predict/coast` on the same loopback service. It returns `wet_probability` for Tel Aviv Coast for the ten minutes from target −4 through +5. Supply `lead_minutes` (15, 30 or 60), `reference_wet_probability` (1 minus the phase 43 dry-class probability), and the reference's per-lead Boolean `active` flag. A quiet issue returns the reference exactly. The [Coast reference producer](../research/45-forward60/acquire.py) computes the reference and flag from the same issue's observations.

Supply phase 47 issue-time predictors by name in `features`. The server sets the Coast coordinates and lead. Omit missing or stale measurements or send JSON null. The service expects the transformed feature values from the [feature builder](../research/47-gauge-fusion/features47.py), including its source delays and units. Match the reference, active flag and feature set to the same issue and lead. The endpoint performs inference on the submitted data. Radar acquisition, gauge collection and preparation of the other sources run upstream. The response includes the fit checksum and whether the correction ran. Repeating the same request yields the same result.

The learned blend applies 23 frozen experts in eight groups. Supply a `subsets` object with both `without_coast_surface` and `kfar_peers`. The former contains the surface fields aggregated with Coast excluded. The latter contains peer and geometry fields aggregated with Hakfar Hayarok as the only eligible donor. Use the same issue, reporting delays and units as the full feature packet. An empty subset represents a genuinely missing source. A legacy active request with no subsets receives the phase 47 forecast and a fallback reason. The response identifies the model used.

The prepared-panel CLI constructs the full request for a supplied issue, lead, phase 43 wet probability and gate. Substitute the matching reference probability and gate from the issue-time producer.

~~~sh
uv run --locked --with scikit-learn==1.7.2 python research/49-coast-combinations/coast_packet.py \
  2026-12-02T09:00:00+02:00 15 0.31 active | \
  curl --fail -H 'Content-Type: application/json' --data-binary @- http://127.0.0.1:8766/predict/coast
~~~

## Service installation

On Linux, to keep the server running under an existing systemd user manager, place the checkout at `~/weather-radar-serving` and install the included unit.

```sh
mkdir -p ~/.config/systemd/user
install -m 644 serving/weather-radar-champion.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now weather-radar-champion.service
```

To update, fast-forward the checkout to a verified release revision, run the parity test, then restart the user service. An SSH tunnel can provide access from another machine without exposing the port on the network. The research collector and independent forecast records stay separate.

### Headless Linux with cron

On a host with an active cron daemon and no persistent user manager, use the single entry in [champion.cron](champion.cron) in the service user's crontab. Preserve other entries and use only one supervisor for this endpoint. The scheduler starts the process within a minute of boot and retries after it exits. A per-user file lock prevents duplicate processes. Logs go to the system journal with the tag `weather-radar-champion`. This configuration does not require root privileges or an interactive login. Updating the checkout changes the code used at the next process start.

## Phone forecast

The private mobile page offers Home and foreground phone location. The Jetson serves a shared regional forecast snapshot. Radar acquisition and motion projection run separately from HTTP requests. At +15 minutes the API uses the official champion. The +30 and +60 rows use their own lead-specific projections and historical calibration, and are labeled experimental. The forecast applies at the displayed target time. Locations outside the supported grid receive a coverage error.

**HTTP API** — POST `/api/forecast` with `Content-Type: application/json` and either `{"place":"home"}` or a JSON object with numeric `latitude` and `longitude`. A successful response has `issued_at`, `scan_at` (ISO 8601 UTC), `status`, `classes`, and `forecasts`. Each forecast includes `lead_minutes`, `target_at`, `experimental`, and an ordered array of five probability fractions. The page displays local Israel times and percentages. HTTP 422 means outside the modeled area. HTTP 503 means data unavailable or expired. Each response carries its original issue and target times. The handler keeps request coordinates out of logs.

**Local preview.** Prepare a private home location file with numeric latitude and longitude fields, and run these commands from the checkout. The research environment needs Python 3.12. The web process uses only the Python standard library and supports Python 3.6+.

```sh
uv run --locked python serving/grid.py --output /tmp/rain-grid.json
python3 serving/mobile.py --snapshot /tmp/rain-grid.json --location .location.json
```

**Headless Jetson.** Place the checkout in `~/weather-radar-mobile` and the private location in `~/.local/share/weather-radar-mobile/home.json` with mode 600. Create the private data directory and build the grid worker once from a minimal context. The container uses the locked research environment and a read-only checkout. The host serves the page on loopback port 8767.

```sh
mkdir -p -m 700 ~/.local/share/weather-radar-mobile/data
tar -cf - pyproject.toml uv.lock serving/Dockerfile.grid | docker build -f serving/Dockerfile.grid -t weather-radar-grid:local -
```

Add the two lines from [mobile.cron](mobile.cron) to the service user's existing crontab. The grid job checks for a new five-minute slot once per minute and retries when IMS frames arrive late. Writes are atomic. A failed update preserves the previous snapshot. Enable private HTTPS once on the Jetson with `sudo tailscale serve --bg --https=443 http://127.0.0.1:8767`. Open the private HTTPS URL on a phone signed into the same Tailscale network. Foreground location requires browser permission. This deployment uses Tailscale Serve and does not enable public Funnel.

## Historical rainy-day replay

Open `/replay` for the Tel Aviv Coast archive. Choose an issue date range and then one of the available forecast times. The replay reconstructs today's models from the radar features recorded for that issue time. Observed labels come from the gauge at the corresponding future target times. These reconstructions are separate from the forecasts saved prospectively by the forward test.

Use `GET /api/history?start=2026-12-02&end=2026-12-02`. Both dates refer to the issue date in Israel and are inclusive. The maximum range is seven days. A successful response contains chronologically ordered `frames`; each includes the issue and scan times, class order, and three horizon forecasts with their target times, probability fractions, experimental flags, and observed gauge classes. Only complete matched forecasts are included. Dates with no complete forecasts return an empty list.

Build the local query database once from the prepared archive. Run the build again when publishing an updated historical dataset. The web server reads `history.sqlite3` beside its regional snapshot by default; `--history-db` overrides the location.

```sh
python3 serving/history.py --build ~/.local/share/weather-radar-mobile/data/history.sqlite3
```

The scheduled Jetson Coast client fetches current IMS scans, Coast minute rain and the five official stations. It builds the two station subsets at the issue-time cutoff and submits three requests to the loopback champion. It publishes the verified responses and field coverage atomically to `coast.json` for the phone. The client omits optional feeds it does not acquire. Acquisition failures leave the previous issue available until it expires. [Client schedule](coast-client.cron) · [Live feature preparation](../research/49-coast-combinations/live_client.py)
