# Forecast releases from main

GitHub Actions checks each PR and runs the same suite again on a push to main.
The release Mac checks GitHub every two minutes while the operator is logged
in and online. It picks the latest main commit with a merged PR and successful
push verification for that exact SHA. It skips superseded commits. A red or
pending main run leaves the last release in place. Rerun a failed check on
the same SHA after resolving an infrastructure outage.

The controller trusts reviewed main code. Restrict repository write and merge
access accordingly. GitHub receives no production credentials. The Mac uses
its existing GitHub CLI and Wrangler sessions and the pinned SSH host key.
The controller never runs PR branches. It installs a separate copy of its
own code so edits in a checkout cannot change the running controller.

## Scope and installation

This updates the public Worker and assets, private phone reader, grid, Coast
client, collector, receipt capture and publisher. It requires the unified
snapshot format, six revision-pinned cron jobs, an existing grid container,
a live Worker deployed with message `main <full SHA>`, and the private owner
origin. Provision the device according to [the serving guide](../serving/README.md)
and [the cutover procedure](../serving/UNIFIED.md) first.

Install once with a persistent Python 3.12+ interpreter, Git, gh, bunx,
the jetson SSH wrapper and the authenticated operator account. Run from
the reviewed checkout. Keep the inventory and generated state private.

```sh
python3 deploy/install.py "$LIVE_COMMIT" "$PRIVATE_INVENTORY"
launchctl print "gui/$(id -u)/local.weather-radar.release"
```

The installer creates a user LaunchAgent and a private directory under
`~/.local/share/weather-radar-deployment`. Inspect `state.json` for the
verified SHA, Worker version and last checked issue. Inspect `release.log`
locally for errors. The job serializes runs with a lock. A sleeping Mac,
expired login or unreachable Jetson delays deployment. It retries staging
on subsequent ticks. Each new revision needs about 120 MB on the device.
Keep the active and previous release and any pending release during cleanup.

## Verification and recovery

The controller checks the current receipt and public forecast, then rechecks
main and CI before publishing. It saves a pending record, deploys the Worker,
switches the six jobs and restarts the reader. It requires a newer issue
within 15 minutes with a matching local upload digest and public timestamp.
A missing station packet can produce a valid radar-only issue. The public
check requires all four leads. For release acceptance also check the signed-out
phone page, paired view, thresholds and archived projection as described in
the cutover procedure.

If verification fails, the controller restores the prior Worker and schedule
and restarts the prior reader. Compatible releases share the immutable
forecast history. If interrupted, it resumes rollback on the next tick.
It refuses to overwrite unrelated Worker or schedule changes. A rolled-back
SHA stays blocked. Review the failure and merge a fix. To retry a transient
failure, first stop the job, check the restored versions and health, and
remove only the failed field from private state. Never clear pending state
to skip recovery.

The paths in `MIGRATIONS` cover the publisher, predictor, policy, dependencies,
container, scheduler, Worker bindings and separately managed services.
Changes there stop the automatic switch. Follow the coordinated migration
procedure for those releases. Obtain explicit approval for champion or
evaluation changes. Controller updates also require a local install.
To replace the controller, wait for any pending release to finish, run
`launchctl bootout "gui/$(id -u)/local.weather-radar.release"`, move the
state directory and LaunchAgent plist to a private backup, and reinstall
against the verified running SHA.
