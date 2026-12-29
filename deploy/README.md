# Forecast releases from main

The Jetson checks the public main ref when its user timer starts and 60 seconds
after each run ends. No Mac, inbound webhook or GitHub runner is required.
Git ref discovery avoids spending REST requests while main stays unchanged.
For a new head the controller checks the matching merged PR and the latest
push run of verify.yml. It checks both again before activation. It skips
superseded heads and leaves the last release running when CI fails.
Retry the same CI run after an infrastructure outage. The controller honors
GitHub rate limit reset and retry times and retries network errors on later ticks.

Only reviewed main code may run in production. Restrict repository write and
merge access. GitHub receives no production credentials. Keep controller
files separate from the checked-out release. Changes to the controller need
a local update on the Jetson.

## Installation and handoff

Start with the [unified serving setup](../serving/UNIFIED.md), six
revision-pinned cron jobs, the grid image, a running phone reader and a
verified release record. The system user needs Git, tar, Python 3.6 or
newer, systemd user services, crontab and Docker. Use the existing forecast
account. The user timer must continue after logout.

1. Check the current Worker version, active Git SHA, private reader and
   public forecast. Wait for any pending deployment to finish. On the Mac,
   stop the old agent with
   `launchctl bootout "gui/$(id -u)/local.weather-radar.release"`.
   Move the plist out of ~/Library/LaunchAgents so login cannot restart it.
   Keep the old controller and state private for recovery.
2. Copy the reviewed deploy directory to a private staging directory on
   the Jetson. Transfer the verified state.json through the trusted SSH
   connection. The record needs the full active commit in `active` and the
   live Worker version ID in `worker`. Never transfer personal login sessions.
3. Run these commands on the Jetson from the staged directory.

```sh
loginctl enable-linger
python3 install.py < "$VERIFIED_STATE"
systemctl --user status weather-radar-release.timer
journalctl --user -u weather-radar-release.service
```

The installer checks the active reader, all six cron paths and lingering.
It copies the controller under ~/.local/share/weather-radar-deployment and
enables the timer. Repeat the same installation to resume a partial copy.
Inspect state.json for the verified revision and last checked issue. Each
new checkout uses about 120 MB plus the local Git cache. Retain the current,
previous and pending releases when reclaiming disk space.

## Cloudflare access

A release with unchanged Worker inputs retains the live Worker version.
The forecast publisher continues using its existing upload key. A change to
the Worker or browser assets requires Docker image node:22 and a dedicated
Cloudflare Workers deployment token. Provision a private cloudflare.env in
the installed controller directory, mode 600. Set CLOUDFLARE_API_TOKEN and
CLOUDFLARE_ACCOUNT_ID there. Keep this file outside Git. The controller
runs the pinned Wrangler CLI in a disposable container with a copy of the
serving files. If the credential file is missing or the initial Worker lookup
fails, the timer retries on later ticks. If Cloudflare rejects a deployment
after the controller records a pending transaction, the controller rolls
back and blocks that SHA. Restore access and follow the recovery steps below.

## Verification and recovery

The controller stages a clean archive on the same filesystem and checks the
current public issue and receipt. It records a pending transaction, updates
the Worker if needed and switches the six cron jobs and private reader.
A separate systemd unit keeps the reader alive after the controller exits.
During activation and rollback the controller allows ten seconds for the previous
reader to exit. It checks the new process and local forecast endpoint every
half second for up to 30 seconds. Only a missing process or a refused connection
allows another attempt. HTTP errors, invalid forecasts and steady-state check
failures still fail immediately.
The release needs a newer scheduled issue within 15 minutes, a matching
upload digest, a fresh public timestamp and all four grid leads. Missing
station input can produce a valid radar-only issue. Also follow the signed-out,
paired and archive checks in the [cutover procedure](../serving/UNIFIED.md).

On failure the controller restores the previous schedule, reader and any
changed Worker. A pending transaction takes priority on the next tick,
including after a reboot. A rolled-back SHA stays blocked. Check the journal
and merge a fix. For a transient failure, stop the timer, wait for the
service to exit, check the restored release, remove only the failed field
in the private state and restart the timer. Never discard pending state.

To replace the controller stop weather-radar-release.timer with systemctl
--user and wait for the service to finish. Preserve the state, private
credentials, units and controller in a private backup. Install the reviewed
replacement against the verified live state. Keep only one controller active.
The MIGRATIONS paths in release.py still require the coordinated procedure.
Champion and evaluation changes require explicit approval.
