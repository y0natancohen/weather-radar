# Phone champion

See the [v7 candidate and migration](../research/74-timeline/README.md) and the [v6 release record](../research/70-dual-hour/COMPLETION.md) for the v5 rollback target and verification evidence. The [serving contract](UNIFIED.md) defines one predictor, one immutable snapshot and one public key. The [configuration](champion.json) selects the implementation. The phone consumes five probabilities and a calibrated rain decision per lead. Only the station pixel can use the same-issue Coast probability.

## Internal loopback experts

Run `python3 serving/champion.py` from a checkout of the reviewed release. The service uses Python 3.6 or later and the frozen parameter file in the repository. It listens on loopback port 8766. A GET to `/health` returns the model checksum. POST a projected, calibrated-model input named `growth` between 0 and 1 to receive five class probabilities summing to one. The units are fractions. Use the +15-minute radar feature returned by the [paired live forecaster](../research/38-forward/live_inputs.py). The HTTP service accepts a prepared feature; radar download, motion estimation and gauge collection run separately.

```sh
curl --fail http://127.0.0.1:8766/health
curl --fail -H 'Content-Type: application/json' -d '{"growth":0.1}' http://127.0.0.1:8766/predict
```

## Internal Coast reference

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

The private mobile page offers Home and foreground phone location. The Jetson serves a shared regional forecast snapshot. Radar acquisition and motion projection run separately from HTTP requests. The 0m estimate projects the newest scan ten minutes to issue time. It estimates total rainfall across the five gauge minutes centered on issue time. The [Phase 59 model](../research/59-local/README.md) adds observed neighborhood echo strength from the last two scans to the projected coverage, echo strength and persistence used by Phase 57. The spatial Now model averages wet probabilities over a 25×25 neighborhood with a one-pixel Gaussian width and reflection at the grid boundary. It retains the center cell’s conditional intensity shares. The archived calibration comes from Tel Aviv Coast. At the matched gauge cell the station expert supplies +15 occurrence. Mix station and regional class probabilities at [+30](../research/66-coast-transfer/README.md) and [+60](../research/65-coast60/README.md). Other cells keep radar occurrence. The [Phase 64 regional fit](../research/64-regional/README.md) uses a radar refit at +15, combined tracking at +30 and neural coverage at +60. Each cell gets its own conditional intensity shares. Matched Coast forecasts keep the prior shares at +15. The API marks +30 and +60 experimental. The forecast applies at the displayed target time. Locations outside the supported grid receive a coverage error.

The v2 grid keeps the four rows in `forecasts` and adds nine rows in `intermediate` at +5, +10, +20, +25, +35, +40, +45, +50 and +55. Each carries five class probabilities, target time, lead, rain threshold and signal. The v1 response and separate station forecast retain their original horizons.

The browser shows Now at the current device minute, followed by 15-minute steps through the last supported time. It displays Israel time and keeps the original issue time visible. Exact targets use the published probabilities. Between targets, the browser linearly interpolates all five classes from the two surrounding rows of one issue. Only fresh, exact targets can display a published rain signal. The page recalculates on minute changes and when it becomes visible. It asks the server to recheck a cached forecast at the 15-minute boundary because the expiry depends on the requested cell.

**HTTP API** — POST `/api/forecast` with `Content-Type: application/json` and either `{"place":"home"}` or a JSON object with numeric `latitude` and `longitude`. A successful response has `issued_at`, `scan_at` (ISO 8601 UTC), `status`, `classes`, and `forecasts`. Each forecast includes `lead_minutes`, `target_at`, `experimental`, and an ordered array of five probability fractions. The page displays local Israel times. Each colored bar segment shows its percentage and class when the label fits. HTTP 422 means outside the modeled area. HTTP 503 means data unavailable or expired. Each response carries its original issue and target times. The handler keeps request coordinates out of logs.

**Local preview.** Prepare a private home location file with numeric latitude and longitude fields, and run these commands from the checkout. The research environment needs Python 3.12. The host web process and expiry worker support Python 3.6+ and use the system python3-cryptography package to sign Web Push requests.

```sh
preview=$(mktemp -d)
uv run --locked python serving/grid.py --output "$preview/grid.json"
PYTHONPATH=serving uv run --locked python - "$preview" <<'PYTHON'
import json, sys, time
from pathlib import Path
from predictor import CHAMPION
root = Path(sys.argv[1])
grid = json.loads((root / 'grid.json').read_bytes())
snapshot = CHAMPION.predict(grid, None, int(time.time()))
(root / 'champion.json').write_text(json.dumps(snapshot))
PYTHON
uv run --locked python serving/mobile.py --snapshot "$preview/champion.json" --location .location.json
```

**Headless Jetson.** Place the checkout in `~/weather-radar-mobile` and the private location in `~/.local/share/weather-radar-mobile/home.json` with mode 600. Create the private data directory and build the grid worker once from a minimal context. The container uses the locked research environment and a read-only checkout. The host serves the page on loopback port 8767.

```sh
mkdir -p -m 700 ~/.local/share/weather-radar-mobile/data
tar -cf - pyproject.toml uv.lock serving/Dockerfile.grid | docker build -f serving/Dockerfile.grid -t weather-radar-grid:local -
```

Save an operator contact URI (HTTPS or mailto) in the private file `~/.local/share/weather-radar-mobile/push-contact`. The expiry worker supplies it to the push provider as the VAPID subject. Add the three lines from [mobile.cron](mobile.cron) to the service user's existing crontab. The grid job checks for a new five-minute slot once per minute and retries when IMS frames arrive late. Writes are atomic. A failed update preserves the previous snapshot. Enable private HTTPS once on the Jetson with `sudo tailscale serve --bg --https=443 http://127.0.0.1:8767`. Open the private HTTPS URL on a phone signed into the same Tailscale network. Foreground location requires browser permission. This deployment uses Tailscale Serve and does not enable public Funnel.

## Manual observations

The live page accepts tags at Home or the current phone location. All authorized visitors share one observer timeline on this private installation. A weather tap covers its location from the tap time until the next tap or twenty minutes, whichever comes first. No data ends coverage immediately without requiring a location fix. The browser uses the server clock for the elapsed and remaining time. Expiry applies while the page is closed. A dry label requires an explicit observation.

The web process stores confirmed events in `observations.sqlite3` beside the grid snapshot. It stores the device subscriptions and VAPID signing key in `reminders.sqlite3`. Keep both databases in the private application data directory. Protect backups of both files. Rebuilding the replay archive does not affect either database. The notification worker checks the latest tag every five seconds. It sends an empty push to each opted-in device, which displays the reminder locally. On iPhone or iPad, add the site to the Home Screen, open it there, and enable the expiry reminder.

Use the following commands on the host to export observations or match forecast targets. The outputs contain location data and belong in private storage. Target input is JSONL with numeric `latitude`, `longitude`, and `target_at` in UTC epoch milliseconds. The match uses the radar pixel and target time. It emits only covered targets and includes the age of the matched observation in milliseconds. Event and interval exports keep eyewitness source identity separate from gauge measurements. Interval starts are inclusive and ends exclusive.

```sh
db="$HOME/.local/share/weather-radar-mobile/data/observations.sqlite3"
python3 serving/eyewitness.py --db "$db" --export events
python3 serving/eyewitness.py --db "$db" --export intervals
python3 serving/match_observations.py --db "$db" < private-targets.jsonl
```

Use `python3 serving/import_home_reports.py --db "$db" --location "$HOME/.local/share/weather-radar-mobile/home.json" < home-rain-ground-truth.json` to load the private chat log. The importer preserves report timestamps, marks the source as `eyewitness_chat`, and treats a stop report as the end of coverage. Repeating an import deduplicates the same reports.

## Historical rainy-day replay

Open `/replay` for the Tel Aviv Coast archive. Choose an issue date range and then one of the available forecast times. The replay reconstructs today's models from the radar features recorded for that issue time. Observed labels come from the gauge at the corresponding future target times. These reconstructions are separate from the forecasts saved prospectively by the forward test.

Use `GET /api/history?start=2026-12-02&end=2026-12-02`. Both dates refer to the issue date in Israel and are inclusive. The maximum range is seven days. A successful response contains chronologically ordered `frames`; each includes the issue and scan times, class order, and three horizon forecasts with their target times, probability fractions, experimental flags, and observed gauge classes. Only complete matched forecasts are included. Dates with no complete forecasts return an empty list.

Build the local query database once from the prepared archive. Run the build again when publishing an updated historical dataset. The web server reads `history.sqlite3` beside its regional snapshot by default; `--history-db` overrides the location.

```sh
python3 serving/history.py --build ~/.local/share/weather-radar-mobile/data/history.sqlite3
```

### Late and invalid radar scans

The grid and Coast jobs request the four exact IMS scans 25, 20, 15 and 10 minutes before issue. They share downloads with the collector in twelve rotating slots under `sources/radar-fetch`. A per-slot lock prevents duplicate requests. Each successful read checks the timestamp, checksum, PNG integrity and radar decoder. A valid dry scan has an indexed palette and transparent background. An all-transparent grayscale image gives no verified rain measurement.

A failed scan leaves the current grid incomplete. The grid still checks the remaining current scans so a later correction can reuse them. Count `radar request` events by scan across grid, Coast and collector logs. These include start time, elapsed milliseconds and result. Cache hits and retry markers do not count as transfers. A rejected PNG can also report size, mode and whether the transparency value equals zero. See the [incident replay](../research/71-availability/README.md).

After a timeout or rejection, the next minute job can retry that timestamp after at least 30 seconds. Each download has at most 12 seconds within the remaining acquisition budget. Provider cooldowns take priority. Look for the scan epoch, error class and byte count in the radar logs. Check the collector request count and next retry before investigating a missed scan. Only the collector records receipt times, after matching the IMS listing. A later correction cannot qualify for an earlier receipt cutoff.

The public compiler accepts only the current five-minute issue. An older complete grid can still serve private capture. When updates stop, the page shows the issue time, marks delays after six minutes and retries while visible. The matched Coast cell expires at 15 minutes and other cells at 30 minutes. If both views expire, the API returns 503 until a newer eligible issue arrives.

The scheduled Coast client uses direct radar and gauge acquisition for the Phase 49 baseline. The production publisher applies the full-strength Phase 51 fit to active leads using auxiliary observations available at issue time. Quiet leads retain the baseline at that stage. The motion policy then uses the latest eligible four-scan sequence from the existing receipt cache, ending 10, 15, 20 or 25 minutes before issue. It projects the radar to each original target. At +15, use a quarter of the motion-weighted radar probability and three quarters of Phase 51. At +30 and +60, add the neighborhood probability difference to Phase 51 log odds. If no complete sequence arrived by issue, preserve the Phase 51 probabilities and record the reason. This case is included in the motion thresholds. Missing tile files, corrupt data or an invalid fit fail the job. The last complete snapshot stays in place. [Client schedule](coast-client.cron) · [Phase 51 fit and evaluation](../research/51-coast-aux-replay/README.md)

### Check forecast inputs

Run `python serving/source_health.py status --root /data/sources --hours 24` in the collector environment. Check `current_poll_state` for failed polls, then `production_observer.coast.input_health` for the number of archived issues with each gap. The health report counts a gap once per issue. Older snapshots without input diagnostics count as untracked.

The private Coast snapshot records the Kfar reading age, missing Coast minutes, missing auxiliary features by lead and fields with zero weights on every lead. A measured zero is valid. The publisher can use the trained missing-input policy when an expected reading is absent. A missing auxiliary cache keeps the existing Phase 49 fallback and records the reason. Never shift an observation to a newer slot. The public projection excludes all these diagnostics.

The collector records deadlines and provider failures without advancing the last successful poll. A partial GFS response can supply good hours. Empty hours preserve prior revisions and the poll reports a failure. Missing capture files also fail the job after the other product has been checked. The cron pipelines use Bash pipefail to preserve errors through syslog. Install the updated schedules together with the matching application release. No changes take effect on the device from editing the checkout.

### Scheduled publication

The existing station and grid processes write private inputs. Run [publish.cron](public/publish.cron) from the full release checkout. It builds the local champion under the publication lock before uploading. The [private server](mobile.cron) reads only that file. The [collector](source-collector.cron) records observations. The [capture](production-capture.cron) archives the champion and both inputs separately. Use a single writer per file. Install all scheduled jobs from the same release.

POST to `/api/forecast?version=2` with Home or coordinates. The response identifies the model. The grid field gives the forecast for the point. The Coast field projects the same forecast at the station for installed clients, if fused. Both views share an issue. Delayed status starts after six minutes. The fused pixel expires after fifteen minutes. Other cells expire after thirty. HTTP 503 means neither view is available. No forecast request contacts providers.

### Public forecast

The Cloudflare Worker in `serving/public` serves the regional and Coast forecasts. The default location is Tel Aviv city center. A visitor can choose their device location for the regional grid. Guest requests can read the forecast for the city center or submitted coordinates. A paired browser can also use the saved Home location, record observations, enable reminders, and open storm replay. Both views use the same page template.

Deploy from `serving/public` with `bunx wrangler@4.173.1 deploy` on the Workers Free plan. Wrangler provisions the `FORECASTS` KV binding and serves the shared browser assets prepared by `prepare_assets.py`. Use a dedicated random publisher credential for the Worker secret `PUBLISH_KEY`.

On the Jetson, keep the Worker HTTPS origin in `origin` and the matching credential in `publish-key` under `~/.local/share/weather-radar/public/`. Restrict the directory to its owner and give the key file mode 600. Add the entry from `publish.cron` to the existing crontab. It checks once a minute and retries failed uploads. The publisher checks one champion receipt. An unchanged issue incurs no additional writes.

Check publication errors with `journalctl -t weather-radar-public`. Open the public page in a signed-out browser and compare the forecast issue times with the source snapshots. The regional forecast expires after 30 minutes and Coast after 15 minutes.


### Pair a phone on the public site

The Worker uses a SQLite-backed Durable Object on the Workers Free plan. Use separate random credentials for the existing forecast uploader, the outbound weather connection and browser enrollment. Keep the existing `PUBLISH_KEY` and `FORECASTS` namespace when deploying. Configure `WEATHER_BRIDGE_KEY` and `OWNER_SESSION_KEY` as Worker secrets. Keep the enrollment signing key on the operator’s Mac. Rotating that key invalidates all browser sessions and unredeemed links.

On the Jetson, run Node 22.23.1 or later with the two modules `serving/public/owner-bridge.mjs` and `serving/public/weather-actions.mjs` from the reviewed commit. Pass the public HTTPS origin file and the private bridge key file as positional arguments. The connector reaches the existing weather service on loopback port 8767 and makes one outbound TLS connection. Use a single Docker container with the existing Node image pinned by digest, host networking, a non-root user, read-only release and configuration mounts, and `--restart unless-stopped`. The connector needs only the origin and bridge key. The Jetson remains the source of truth for Home, observations, replay and reminder subscriptions. If connectivity drops, the phone retains unconfirmed tags with their original IDs and times for retry.

On the Mac, issue one private link per browser. With the operator files in a private directory, run this from the repository root:

```sh
state="$HOME/.config/weather-radar/owner"
link_dir=$(mktemp -d)
python3 serving/public/pair_owner.py --origin-file "$state/origin" --key-file "$state/pairing-key" --output "$link_dir/phone-link"
```

Open the link on the phone within 15 minutes and tap **Enable weather tagging**. The one-use token is carried in the URL fragment and redeemed in a same-origin request. The host-only browser cookie expires after 30 days. Reload the usual bookmark and check the controls below the forecast. To enable expiry notifications, grant permission on the public origin. On iOS, open the installed Home Screen app to enroll in reminders.

Check each release in a signed-out browser and a paired browser. Compare a newly published Coast issue across all three leads. For the paired browser, check the existing tag status, location controls and historical replay. Verify writes and outage retries against a temporary observation database before release. Keep the previous Worker version and Jetson release for rollback.


### Spatial forecast release

Use the [matched Coast evidence](../research/coast-transfer/DECISION.md) and [hour decision](../research/70-dual-hour/README.md). Check the frozen anchor thresholds with `uv run --locked python research/70-dual-hour/decision70.py | cmp - research/unified/thresholds-v6.json`. Check the full policy with `uv run --locked python research/74-timeline/decision74.py | cmp - serving/thresholds.json`. Keep the Coast client, spatial module, Phase 57 and 58 fit files, Phase 51 inputs, regional Phase 59, 64, 69 and 70 fits, the [Phase 74 motion fit](timeline_motion.json) and all readers in the same immutable release. Keep the source collector, five-minute cutoff, lock and retry schedules unchanged.

Follow the [single champion rollout and rollback procedure](UNIFIED.md#delivery-and-acceptance). Readers reject snapshots from a different release. Keep the source cache and historical forecasts intact.
