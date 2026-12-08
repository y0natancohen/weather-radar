# Active-weather transition experiments at +15 minutes

Keep the calibrated-growth champion. The previous full-weight radar/gauge adjustment again won selection. The additional archive-gap replay favored the champion on all three wet episodes.

| Adjustment | Selection active RPS | Reviewed storms active RPS | Reviewed storms with better wet RPS than champion |
|---|---:|---:|---:|
| Champion | 0.032402 | 0.029336 | — |
| Original challenger | 0.032014 | 0.029103 | 6/13 |
| Apply only after a reported gauge tip | 0.032520 | 0.029038 | 6/13 |
| Floor rain probability at the champion when radar is present and gauge still dry | 0.032449 | 0.029047 | 10/13 |
| Also cap the probability when the radar is quiet and recent gauge is dry | 0.032449 | 0.029047 | 10/13 |
| Remove only the quiet-gauge adjustment when radar is present | 0.032670 | 0.029044 | 8/13 |
| Halve the gauge adjustment when radar is fading and the latest gauge interval was dry | 0.032409 | 0.029184 | 8/13 |
| Apply both gauge-term changes | 0.032717 | 0.029154 | 8/13 |

The floor turned four of the seven previous storm losses into wins. During selection its mean rain probability on active dry timestamps rose to 5.53% from the champion's 5.41%, and its overall score worsened. The additional ceiling yielded identical aggregate scores on both splits. The same 13 storms informed these changes and cannot establish transfer.

The three archive-gap episodes contributed 26 wet targets, including 23 from December 29, 2025. On the design-weighted active clock the original challenger scored 0.022409 against the champion's 0.022119. Two episodes occurred after the selection calendar. All three dates lay in earlier project research windows. Forecasts on future, previously unexamined storms are required for an independent forward evaluation.

[Per-storm transitions](DIAGNOSIS.md) · [Model comparisons](scores.json) · [Gauge-only interventions](gauge-term.json) · [Additional storms](buffer_scores.json)
