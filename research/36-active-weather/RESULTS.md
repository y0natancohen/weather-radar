# Forecasts when users have a reason to check

Use sampling-corrected, equally weighted five-class RPS during active weather as the primary product score. Keep dry breaks during unsettled weather. Use all-weather calibration, missed wet targets during quiet conditions, and dry-day false alarms as checks. The current active-weather rule uses local radar predictors and recent delayed gauge readings. Incomplete gauge history keeps the forecast in scope.

The archive replay marked 15.9% of design-weighted supported times active. This covered all 211 verified wet targets across 13 confirmation storms, including each storm's first supported wet target. None qualified solely because of missing gauge history. This is an evaluation of archived forecasts with available inputs and cannot establish the true detection rate for every storm onset.

| Quiet training targets | Active-weather RPS | Wet RPS during active weather | Dry RPS during active weather |
|---|---:|---:|---:|
| Existing champion | 0.029336 | 0.51616 | 0.005734 |
| Full weight | 0.029103 | 0.51283 | 0.005651 |
| 10% weight | 0.029164 | 0.51377 | 0.005669 |
| Excluded | 0.029171 | 0.51386 | 0.005672 |

Full weight won selection. On confirmation it gained 0.79% on active forecasts, 1.20% across 22 completely observed mixed days, and 0.65% on wet timestamps. Six storms improved and seven worsened. The paired seven-day interval for active-weather gain was −3.01% to +4.50%. Keep the champion until independent storm data support promotion.

On active timestamps that verified dry, mean rain probability fell from 2.908% to 2.864%. On the 115 fully observed dry days, mean probability across radar-supported timestamps fell from 0.363% to 0.361%, with zero forecasts reaching 10% for either model. The correction was applied only in active weather. These dates have been used in earlier research.

[Protocol](PROTOCOL.md) · [Full scores](results.json)
