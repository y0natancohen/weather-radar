# Nearby radar and conflicting reports

The existing radar-and-gauge challenger retained its historical selection lead. Keep the official radar-growth champion and the existing forward comparison. Adding nearby radar contrast improved wet forecasts on the reviewed confirmation dates, but increased dry-timestamp error above both reference models.

| Model | Active selection RPS | Active confirmation RPS | Wet RPS during active weather | Dry RPS during active weather | RPS when signals disagreed |
|---|---:|---:|---:|---:|---:|
| Official champion | 0.032402 | 0.029336 | 0.516160 | 0.005734 | **0.009070** |
| Existing radar-and-gauge challenger | **0.032014** | **0.029103** | 0.512827 | **0.005651** | 0.009160 |
| Add neighborhood contrast | 0.032146 | 0.029163 | **0.511682** | 0.005769 | 0.009134 |
| Add signed disagreement | 0.032014 | 0.029103 | 0.512827 | 0.005651 | 0.009160 |
| Add both | 0.032146 | 0.029163 | 0.511682 | 0.005769 | 0.009134 |

Lower is better in every column. The last three columns use confirmation dates. The signed-disagreement correction received zero weight when fitted alone and negligible weight alongside neighborhood contrast. For the selected existing challenger, the paired seven-day 95% interval for overall active-weather gain against the champion was −3.01% to +4.50%. Wet RPS improved in six of 13 storms.

The disagreement diagnostic contained 57 verified wet targets and 51 design-sampled dry controls. In 106 cases radar indicated activity while the delayed gauge hour was dry. Only two cases had recent gauge rain with zero radar signal, and both verified dry. This sample tells us little about the second situation. The diagnostic compares issue-time evidence; it does not establish how often a user felt uncertain or how well probabilities near 50% were calibrated. All confirmation dates have been examined previously.

[Registered protocol](PROTOCOL.md) · [Scores, counts and fitted coefficients](results.json) · [Reproducible comparison](evaluate.py)
