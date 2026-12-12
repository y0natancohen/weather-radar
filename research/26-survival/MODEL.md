# Does offshore echo persistence predict rain reaching the coast?

The target is measurable rain in the single minute ending 15 minutes after issue at Tel Aviv Coast. Four radar scans five minutes apart end ten minutes before the simulated issue. Eastward movement of the two most recent images provides a velocity for projecting a 9 × 9 pixel patch back from the gauge to each of the four images. Within that moving patch the three features are (1) echoes present now and in at least two earlier scans, (2) echoes present now and in none of the earlier scans, and (3) echoes absent now and present in at least two earlier scans. Westward and stationary tracks leave calibrated growth unchanged. The tracking uses a single velocity per origin and may mismatch individual cells. All changes use images available at simulated issue. Historical receipt times are unknown.

The older development split provided fits for persistence, decay and both together. Recent development selected both with Brier 0.016997 against growth 0.017170. Frozen after refitting both development splits, the model reduced probabilities for persistent echoes and raised them for newly observed or departed echoes. This harmed fixed selection. Mean probability fell from 1.14% to 1.05% against a weighted observed 1.47%. Wet error increased more than dry error declined. Onset Brier rose from 0.7274 to 0.7596 across 12 onsets. On the largest weighted loss, the entire tracked patch was persistently wet; the model lowered the January 1 23:20 forecast from 39.32% to 31.21% and rain reached the gauge. On January 12 at 21:40 the model correctly lowered a dry forecast, shortly after three consecutive wet minutes.

As a follow-up diagnostic after this selection result, we refitted the same three features with directional constraints. Only newly observed echoes received a nonzero coefficient. This largely eliminated the loss, but fixed selection gained just 0.004%, with its interval spanning zero. That comparison is exploratory. Keep the +15 calibrated growth incumbent. Next examine whether apparent new echoes in the Lagrangian patch reflect real growth or translation error, using independent radar frames before issue.

| Calendar | Targets | Wet targets / dates | Unrestricted skill vs growth (95% paired interval) | Skill vs timing correction | Constrained diagnostic vs growth |
|---|---:|---:|---:|---:|---:|
| selection | 788 | 120 / 10 | -2.84% (-3.93% to -0.95%) | -2.93% | +0.004% |
| november | 629 | 150 / 5 | -2.58% (-2.68% to -2.52%) | -2.66% | +0.153% |
| february | 334 | 26 / 3 | -4.66% (-5.84% to +0.00%) | -5.56% | +0.163% |
| dense winter | 14,618 | 146 / 16 | -1.25% (-4.49% to +2.07%) | -1.28% | +0.104% |
| dense january | 3,446 | 9 / 2 | -2.28% (-3.48% to +11.66%) | -2.32% | +0.082% |
| dense february | 6,374 | 26 / 3 | +0.40% (-2.76% to +27.27%) | -0.31% | +0.078% |
| dense march | 2,815 | 1 / 1 | +6.13% (+0.01% to +8.16%) | +3.90% | -0.990% |

The weighted selection and transfer rows use their original inclusion weights. Dense rows use each supported query once. The weighted and dense February rows overlap. March had a single wet target. All repeats are retrospective. [Scores, NLL, calibration, error cases and paired intervals](lifetime-scores.json) · [Frozen coefficients and development scores](lifetime-lock.json)
