# Choosing the Coast blend from radar and gauge agreement

**Decision: retain Phase 51.** The weather-conditioned selector increased overall Brier error from 0.055619 to 0.056584, a 1.7% loss. It reduced error on December 7–8 but increased error on the longer November 23–December 6 block. The unconditional 50/50 mixture also beat the selector overall. The selector met the one-hour detection gate and missed the probability-score gate. [Registration](PROTOCOL.md) · [Banked results](scores.json)

## Verification at the Coast gauge

The archive supplied 13,524 gauge-labeled forecast/lead pairs across the two study panels. The three controls and the selector shared the 12,156 pairs with complete matched forecasts, including 1,314 wet outcomes. Each lead counts equally in overall Brier error. The Phase 51 score reproduced its published value on each panel and the combined evaluation within 0.000000000001. The fixed Phase 49 recipe used the same official-station inputs available to the production baseline. Its historical all-source configuration had different inputs.

| Forecast | +15 Brier | +30 Brier | +60 Brier | Overall Brier |
|---|---:|---:|---:|---:|
| Phase 51 | 0.042890 | 0.054422 | 0.069546 | 0.055619 |
| Fixed Phase 49 recipe | 0.045241 | 0.056322 | 0.071770 | 0.057778 |
| Unconditional 50/50 mixture | 0.043691 | 0.054911 | 0.070157 | 0.056253 |
| Weather-conditioned selector | 0.044076 | 0.055591 | 0.070085 | 0.056584 |

The paired 95% interval for the selector's overall Brier improvement over Phase 51 was −0.003087 to +0.000901. The 3,000 draws resampled whole UTC issue dates. The 16 dates include overlapping verification windows and storms that may span midnight. On the 14-day panel, the selector scored 0.058734 against Phase 51's 0.057167. On the final two days, it scored 0.042053 against 0.045162.

## Misses and false alarms

At the fixed 30% rain-call threshold, the selector removed 51 one-hour false alarms and lost 30 hits. It detected 22 of 78 onsets and 175 of 360 continuing wet windows. Phase 51 detected 26 onsets and 201 continuing wet windows. On the first dry window after rain, the selector issued 24 rain calls and Phase 51 issued 30.

| +60 forecast at 30% | Hits | False alarms | Misses | Correct dry |
|---|---:|---:|---:|---:|
| Phase 51 | 227 | 239 | 211 | 3,365 |
| Fixed Phase 49 recipe | 167 | 157 | 271 | 3,447 |
| Unconditional 50/50 mixture | 197 | 191 | 241 | 3,413 |
| Weather-conditioned selector | 197 | 188 | 241 | 3,416 |

At the same budget of 239 false positives, the selector and the unconditional mixture each detected 235 wet windows. Under the same threshold-selection procedure Phase 51 detected 229. The diagnostic selects a separate threshold for each forecast on the labeled evaluation sample. These counts compare probability rankings. They do not establish a new operating threshold.

The selector used the fixed forecast on 3,977 active cases, chose Phase 51 on 1,727 active cases, and fell back to Phase 51 on 159 active cases with missing measurements. The remaining 6,293 cases were quiet. Both test panels appeared in prior research, and historical inputs use assumed publication delays. This comparison provides no fresh-weather or home-location validation.

## Reproduce

In the locked research environment, set the cache path to the archive used for Phase 51. The command reads the archived inputs and the checked-in frozen fits and writes the banked score file. [Phase 51 archive description](../51-coast-aux-replay/README.md)

~~~sh
uv run --locked python research/52-coast-regime/run.py --cache "$RADAR_CACHE"
~~~

[Reproduction script](REPLAY.md) · [Standalone evidence report](report.html)
