# Learned edge and gap correction

**Reject on development.** The previous growth model scored 0.64223 on weighted 15-minute CSI. A learned logistic correction scored 0.63941 using a single operating cutoff fitted on out-of-fold predictions. With strictly nested cutoff selection the score was 0.63988. Its frozen version did not advance to selection.

| Result (out-of-fold, single cutoff) | Parent | Learned |
|---|---:|---:|
| Central CSI | .62430 | .61887 |
| First 14 days, weighted CSI | .34424 | .35979 |
| Last 14 days, weighted CSI | .66469 | .66175 |
| Central hits | 6,700 | 6,586 |
| Central false alarms | 2,714 | 2,624 |
| Central misses | 1,318 | 1,432 |

The correction reduced central false alarms by 90 but added 114 missed echoes. The missed-pixel sample had more visible rain shortly before target time than the parent's misses did. At +10 minutes, 38.3% of its misses already had rain versus 35.9% for the parent. The remaining error mix warrants attention to disappearing and flickering echoes.

The experiment used 543 starts. A separate model predicted each of four contiguous seven-day blocks, excluding neighboring dates from the fit. Its predictors combined the frozen parent score with local spatial contrast, intensity, incoming movement, change and four past pixel states. The fit included all central pixels and a seeded sample of outer pixels weighted for the 60/40 geographic target. The operating cutoff of 0.30 was selected from six values on out-of-fold development predictions. Separately, the nested score trained and selected thresholds without using the outer fold at either step. The model saw zero selection or independent dates. No new dependency is required.

[Out-of-fold scores and temporal audits](dev.json) · [Frozen fit](freeze.json) · [Training and prediction](../learned.py)
