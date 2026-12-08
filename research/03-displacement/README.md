# Does a position correction improve Tel Aviv rain alerts?

At 15 minutes, 827 of the 1,968 missed central wet pixels lay within two radar pixels of a predicted echo (42%). One of six missed home echoes was that close. A near miss can arise from the predicted size, shape, timing or position of a storm.

The development period supplied 543 complete hourly starts. A one-pixel east and one-pixel south translation raised weighted CSI by 0.0063 on those dates. On 580 complete starts in the next four weeks, that translation reduced weighted CSI by 0.0037. An alternative estimated the last forecast's offset using only scans already available at issue time. It improved the selection score by 0.0051. Its paired 95% interval included zero (−0.0002 to +0.0096). Keep the current alert model.

| Scan lead | Fixed translation, weighted CSI change | Recent measured translation, weighted CSI change |
|---:|---:|---:|
| 5 min | 0.0000 | +0.0038 |
| 10 min | +0.0018 | +0.0053 |
| 15 min | −0.0037 | +0.0051 |
| 30 min | +0.0005 | −0.0008 |
| 60 min | −0.0008 | +0.0006 |

At 15 minutes the recently measured translation raised central CSI from 0.5315 to 0.5404 and reduced outer CSI from 0.5519 to 0.5514. The home result changed from 20 hits, 6 misses and 12 false alarms to 19 hits, 7 misses and 10 false alarms.

The zero-shift counts matched the previous study for all five horizons and all three areas in both periods. The comparison used the same forecast and observation pixels for every variant. Uncertainty intervals use 2,000 paired resamples of calendar two-day blocks, seed 42. The independent blind archive remained reserved.

Run `research/displacement_study.py` with the evaluation Python environment, then run `research/03-displacement/summarize.py`.
