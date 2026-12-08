# Local champion inference

Run `python3 serving/champion.py` from a checkout of the reviewed release. The service uses Python 3.6 or later and the frozen parameter file in the repository. It listens on loopback port 8766. A GET to `/health` returns the model checksum. POST a projected, calibrated-model input named `growth` between 0 and 1 to receive five class probabilities summing to one. The units are fractions. Use the +15-minute radar feature returned by the [paired live forecaster](../research/38-forward/live_inputs.py). The HTTP service accepts a prepared feature; radar download, motion estimation and gauge collection run separately.

```sh
curl --fail http://127.0.0.1:8766/health
curl --fail -H 'Content-Type: application/json' -d '{"growth":0.1}' http://127.0.0.1:8766/predict
```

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
