# Ten-minute peak ground truth

Run `uv run --locked python research/43-peak/run_trials.py` from the repository root. Test with `uv run --locked python -m unittest discover -s research/43-peak`. Use the maximum valid one-minute reading across target −4 through +5 minutes; any missing reading makes the target unknown. See the [research guide](../../RESEARCH_GUIDE.md) for provisional class boundaries. The five-minute-sum experiment retains its original labels and scores.

The ten configurations and chronological selection procedure match [phase 42](../42-centered/PROTOCOL.md). Entire peak target windows must lie inside their calendar block. Use exact-minute RPS as a secondary diagnostic. The new score measures a different outcome from earlier research. The deployed model is scored here on the same peak labels as the challengers.

February selected **specialist_blend**, an equal probability blend of nonlinear radar coverage and the radar–gauge interaction fit. On the five later confirmation storms, mean active RPS across leads was **0.07426**, versus **0.09208** for the serving model (19.4% lower). These are previously examined retrospective dates.

| Lead | Serving RPS | Selected RPS | Active cases |
|---|---:|---:|---:|
| +15 | 0.08636 | 0.06632 | 1570 |
| +30 | 0.09208 | 0.07250 | 1595 |
| +60 | 0.09779 | 0.08395 | 1625 |
