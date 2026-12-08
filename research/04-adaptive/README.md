# Storm-specific smoothing

On the four-week selection period, use wider smoothing when at least 5% of the current 66×66 radar grid shows an echo. This was the strongest of the five shortlisted forecasts. At 15 minutes the weighted CSI improved from 0.5397 to 0.5528. At 30 and 60 minutes it improved by 0.0136 and 0.0154. In central Tel Aviv it detected 140 additional wet pixels and produced 26 fewer false alarms at 15 minutes. At the home pixel, the result changed from 20 hits, 6 misses and 12 false alarms to 21 hits, 5 misses and 10 false alarms. There were 26 wet home observations.

The development block supplied 543 complete starts and selection supplied 580. A rule based on the last two observed forecast errors gained 0.0072 weighted CSI at 15 minutes. Always using the wide schedule gained 0.0119. The improvement of the 5% rule over simply using the wide schedule was 0.0012 on selection. A separate winter is needed to test whether the improvement over the incumbent holds.

The registration specifies the limited search. The locked selection packet includes the source hash and selection counts. Run `research/adaptive_regime.py` with the evaluation Python environment for development and selection, then `research/04-adaptive/freeze.py` to check the selection packet.
