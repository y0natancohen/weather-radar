# Municipal gauge discrepancies and coastal rain

**Decision: retain Phase 51.** The registered correction raised Coast Brier error by 0.00000084 during the municipal overlap. At 12 held-out gauges it lowered Brier by 0.00000070, and the simpler transported-gauge control did better. The correction failed the two-population gate. The counts of misses and false alarms at 30% were identical to baseline at every lead on both populations.

| Calendar and target | Matched forecasts / wet | Usable municipal donor, radar and wind | Baseline Brier | Transported gauges | Transported discrepancies |
|---|---:|---:|---:|---:|---:|
| Coast, Nov 23–Dec 8 | 12,156 / 1,314 | 822 | 0.05561922 | 0.05561926 | 0.05561933 |
| Coast, Dec 7–8 | 1,566 / 84 | 822 | 0.04516199 | 0.04516234 | 0.04516284 |
| Held-out municipal gauges, Dec 7–9 | 9,477 / 864 | 5,001 | 0.06437900 | 0.06436384 | 0.06437830 |

The Coast baseline is the frozen Phase 51 full correction. The municipal baseline is the Phase 48 experiment 9 model, trained with five official stations and evaluated with available peer gauges. Every municipal forecast hides the target station's past rain. Its later measured ten-minute accumulation supplies the label. Scores average within each station and lead, then weight station–lead cells equally. [Protocol](PROTOCOL.md)

| Target | Baseline → discrepancy Brier at +15 | At +30 | At +60 | +60 misses / false alarms in both arms |
|---|---:|---:|---:|---:|
| Coast, Dec 7–8 | 0.02821928 → 0.02822157 | 0.04674609 → 0.04674634 | 0.06052061 → 0.06052060 | 20 / 54 |
| Held-out municipal gauges | 0.05415043 → 0.05414792 | 0.06577633 → 0.06577674 | 0.07321024 → 0.07321024 | 207 / 173 |

Only the +15 municipal transported-gauge control reduced the number of misses, from 117 to 116, at the same 146 false alarms. The discrepancy lowered all-lead Brier at four of the twelve municipal stations. On active-weather cases, the Coast overlap Brier changed from 0.06484590 to 0.06484748 and municipal Brier changed from 0.11397844 to 0.11397705. [All scores and counts](scores.json)

The radar calibration used five official gauges and their collocated radar scans in 2025. The wet frequency ranged from 0.56% in the zero-echo bin to 66.2% in the highest coverage bin. The replay required a measured donor interval, both scans, and a delayed wind reading. Of the eligible cases, 73 Coast and 494 municipal outcomes were wet. These figures count overlapping windows and leads. The municipal panel covers one shared storm, which cannot provide a between-storm uncertainty estimate. Actual receipt times are unknown for these historical municipal records.

## Reproduce

Set the cache argument to the existing Phase 47–49 archive with its panel, reference predictions and Coast minute readings. Run from the repository root. The script checks both reconstructed baselines against the published scores before writing results.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --locked --with scikit-learn==1.7.2 python research/54-municipal-residuals/run.py --cache "$RADAR_CACHE"
```

[Reproduction script](REPLAY.md) · [Standalone evidence report](report.html)
