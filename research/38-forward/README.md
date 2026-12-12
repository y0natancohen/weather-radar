# Tel Aviv forward test

Every five minutes, the collector has one minute to write both frozen +15-minute forecasts at the configured home radar pixel and the Tel Aviv Coast gauge pixel. Both sites and both models share one transaction. The database records the actual issue time, target, active-weather flag, input features, model lock hash, four radar scan receipts and the IDs of the gauge input receipts. It skips expired slots. The home forecast uses the coast gauge as a verification proxy. The forecast made at the gauge site is the primary benchmark.

The forecast uses only gauge data available by issue, with a cutoff 20 minutes before the nominal issue. A later process joins the complete five-minute gauge window centered on the target. The classifier uses the increment at the target and the centered accumulation to distinguish the measurable intensity classes. An absent reading keeps the outcome pending. The full forecast, gauge readings, source receipts and matched outcomes have database protections against updates and deletions.

On macOS, run the following from the repository root to install with uv and launchd. The install snapshots the model, its code dependencies and the private location file under the user's Application Support directory. The collector runs while the Mac is awake and the user session is available. Periods of downtime remain missing. The service checks for work every 20 seconds so brief publication delays can be retried within the issue minute. Home location and observations stay in the private local installation.

```sh
python3 research/38-forward/install_macos.py
```

The default state directory is `~/Library/Application Support/WeatherRadar/`. Open `home-forecasts.txt` for the latest 24 hours in local time. It shows the two probability vectors in order from dry through heavy and the gauge label when available. The append-only forecast table in `forward.sqlite3` keeps the entire trial. Service failures appear in `service-errors.log` or the database attempts table.

December 8 is warmup. The independent study covers issues from December 9, 2026 through February 28, 2027, Israel time. The status command reports coverage during the trial and computes the final-window scores after the last target window. Interpret those scores alongside the number of matched forecasts and independent storms. The optional `--interim` flag explicitly requests provisional scores. Use the scorer in the frozen snapshot installed with the service for the final comparison.

```sh
d="$HOME/Library/Application Support/WeatherRadar"
"$d/venv/bin/python" research/38-forward/score.py
launchctl print "gui/$(id -u)/local.weatherradar.forward"
```

[Forward-test protocol](../37-transitions/PROTOCOL.md)
