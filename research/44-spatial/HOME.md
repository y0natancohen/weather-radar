# Independent observations at home

On December 8 the local logger contained zero timestamped manual rain reports and zero manual dry reports. The existing +15-minute forward archive contained 44 home forecast rows at the time of the check. There were no forecast–observation pairs to score. The radar overlay and Coast verification rows are indirect observations for home.

From the local project checkout, record one observation at home at the time you make it:

```sh
uv run rain.py --observe rain
```

Use `--observe dry` when it is dry. The logger writes the Israel-local check time in the private, ignored `rain.log`. It assumes the observer is at the configured home. Record both outcomes, including during dry breaks. Checks planned in advance and made before reading the forecast help reduce reporting bias. Keep opportunistic checks distinguishable in any later analysis.

To evaluate wet/dry predictions, check at a five-minute target time and pair the report with a home forecast for that target minute that was written before the observation. Convert both clocks to UTC, count each target once and flag conflicting reports. Compare the recorded probability of any rain (one minus the dry probability) using binary Brier scores. Report the matching rate and storm-level sample counts. A snapshot from a person can verify the subjective point-in-time outcome only. The five-class peak target requires a local instrument capable of measuring minute accumulations and distinguishing sensor outages from zero rainfall. Preserve the raw ten readings for every verified peak window.
