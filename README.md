# Tel Aviv rain nowcast

Use the [Coast history](research/coast-history/README.md) for training history, evaluation and coverage reports. The [benchmark](research/coast-benchmark/DECISIONS.md) reads the registered issue schedule from the same `history.npz`.

Rank unified rain forecasts with [four-lead ranked probability score](research/coast-benchmark/DECISIONS.md) on peak three-minute rainfall rates. The [quarter-weight release](research/82-quarter/RELEASE.md) serves Dry, Light, Moderate, Heavy and Violent.

The phone reads one [configured champion](serving/champion.json). The [predictor](serving/predictor.py) combines radar and a same-issue station expert at the Tel Aviv Coast cell. It returns five intensity probabilities every five minutes from Now through +60. The gauge cell uses the station expert at +15 and blends station and regional radar at [+30](research/66-coast-transfer/README.md) and [+60](research/70-dual-hour/README.md). Other locations use [regional radar fits](research/69-regional-release/README.md) with a neural blend at +15 and a conditional model at +30 and neural occurrence at +60. [Release record and follow-up research](research/70-dual-hour/COMPLETION.md) · [Serving contract](serving/UNIFIED.md) · [Experiment plan](research/unified/PLAN.md) · [Evidence](research/unified/RESULTS.md)

[Start the next research session](RESEARCH_ROADMAP.md) · [Research guide](RESEARCH_GUIDE.md) · [Serving notes](serving/README.md) · [Model decision](experiments_log/CURRENT_STATE.md) · [Experiment ledger](experiments_log/DECISIONS.md) · [Archive and attribution](research/ARTIFACTS.md)

## Run a paired forecast

From the checkout root, use uv and Python 3.12. Live requests need curl, network access to the Israel Meteorological Service and four consecutive radar scans. Install an OpenMP-capable compiler before the first dependency sync. On Linux, use GCC with its OpenMP development libraries. On macOS with Homebrew, configure LLVM and the OpenMP runtime for this shell.

```sh
brew install llvm libomp
export CC="$(brew --prefix llvm)/bin/clang"
export CXX="$(brew --prefix llvm)/bin/clang++"
export SDKROOT="$(xcrun --show-sdk-path)"
export CPPFLAGS="-I$(brew --prefix libomp)/include"
export LDFLAGS="-L$(brew --prefix libomp)/lib -Wl,-rpath,$(brew --prefix libomp)/lib"
```

```sh
uv sync --locked
uv run --locked python research/38-forward/preview.py
```

The preview defaults to the public Tel Aviv Coast station. For another point in the evaluated Tel Aviv area, pass a local JSON file with numeric `latitude` and `longitude` fields. Use `.location.json` in the checkout root for the background collector. Git ignores that file.

```sh
uv run --locked python research/38-forward/preview.py --location .location.json
```

The output includes the five-minute issue slot, actual generation time, target in Israel time, active-weather flag, and both probability vectors. The preview makes a live request and keeps the forward-test database separate. A missing radar scan produces an unavailable forecast. Preview percentages are rounded for display.

## Verify the original release and replay its disagreement study

```sh
uv run --locked python -m unittest discover -s research/38-forward
uv run --locked python research/39-ambiguity/evaluate.py
```

The replay fits the radar-neighborhood and radar/gauge disagreement candidates on the historical training split and writes `research/39-ambiguity/results.json`. Compare active-weather ranked probability score (lower is better) and the dry/wet error checks. The primary model parameters and candidate protocol are frozen. [Parameters](research/37-transitions/lock.json) · [Disagreement study](research/39-ambiguity/RESULTS.md)

## Run the forward test on macOS

With the local location file in place, install the five-minute collector under your user account. It writes both forecasts before the target and matches them later to the five-minute gauge window. The home forecast uses the coastal gauge as a proxy. The paired predictions at the gauge site provide the primary comparison.

```sh
python3 research/38-forward/install_macos.py
uv run --locked python research/38-forward/score.py
```

The default output directory is `~/Library/Application Support/WeatherRadar/`. Open `home-forecasts.txt` for the latest 24 hours. The protected study window is December 9, 2026 through February 28, 2027 in Israel time. The service records eligible forecasts while the Mac is awake and the user session is available. [Collector operation and status](research/38-forward/README.md)

## Radar echo logger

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

## Historical radar-echo model selection

On 7 December 2026 the owner promoted the experimental three-scan Lucas–Kanade tracker with Gaussian smoothing (sigma 2 pixels) and an echo threshold of 0.35. The historical judge recorded HOLD because 522 of 670 blind starts met the input requirements, below the required 536. On those cases the weighted 15-minute CSI increased from 0.455 to 0.518.

The primary and previous forecasts use the same three consecutive scans. The logger prints the exact verification time, rounded to the five-minute radar grid closest to 15 minutes after the check. `primary` and `previous` each predict an echo at the home pixel at that time. The cutoff is an internal decision threshold. A missing historical scan leaves the current observation available and the forecast marked unavailable. Use the replay's Python 3.12 and pySTEPS build prerequisites for this CLI.

[Automatic releases from main](deploy/README.md)
