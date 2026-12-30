# Phase 63 · Learning where echoes will appear

**Keep the current tracker and rain forecasts.** A network trained on local radar beat both optical-flow references on selection. Its March advantage lasted only at +15. At +60 the network missed most of the echo area. Pure rank Lucas–Kanade (LK) remains a strong research control.

[Protocol](PROTOCOL.md) · [Rain transfer](RAIN.md) · [Selection](selection.json) · [March](confirmation.json) · [December](receipts.json) · [Frozen weights](arms.json)

## Standalone radar

Each row uses one method across all leads. Higher mean FSS is better. The lead columns below are the March replay. Every model saw identical targets within each horizon. January–February selected the method and one cutoff for all leads. March was previously inspected in Phase 62. Neither period qualifies for promotion.

| Method | Selection mean | March +15 | +30 | +60 | March mean |
|---|---:|---:|---:|---:|---:|
| Persistence | .31140 | .27035 | .16371 | .10153 | .17853 |
| Combined reference | .62313 | .49262 | .31418 | .27487 | .36055 |
| Rank LK | .62833 | .56196 | .40548 | .32239 | **.42994** |
| Rank LK, Gaussian σ=2 | .62146 | .55248 | .39203 | .31775 | .42075 |
| Rank LK, Gaussian σ=5 | .62665 | .51177 | .36149 | .31402 | .39576 |
| Rank LK, Gaussian σ=10 | .62767 | .47548 | .33407 | .27970 | .36308 |
| Single-flow neural | .65008 | .53476 | .35910 | .16856 | .35414 |
| Dual-flow neural, selected | **.67442** | **.57621** | .35310 | .13371 | .35434 |

The [Phase 62 benchmark](../62-radar-tracking/TRACKING.md) scores an echo when predicted coverage reaches 0.5. Here each new method emits a binary mask using its selected cutoff. Both networks use 0.34. Rank ≥9 uses the original projected intensity class, with integer thresholds preserved. Mean FSS averages the three 9×9 neighborhood scores after pooling each zone separately. Input scans stop ten minutes before issue. The verifying scans follow the last input by 25, 40 and 70 minutes.

The selection comparison used 9,307 / 9,262 / 9,186 targets and ten fully supported storms. The March comparison had 2,480 / 2,446 / 2,375 targets but only **two** fully supported storms. In 5,000 paired group draws only 90.08% yielded a defined March comparison. The neural difference from combined was −.00621 (conditional 95% interval −.01141 to +.03728). Against rank it was −.07560 (−.07807 to −.06019). The sample misses both the ten-storm and 95% support requirements. March also fails the +60 FSS and central CSI safeguards. All controls reproduced their archived FSS at every lead.

## December receipt check

The December 10–17 ledger contains 1,825 scans. At 801 issue times all four inputs had arrived by the ten-minute deadline. Of those, 777, 762 and 769 had verifying radar at +15, +30 and +60. A short series with storms at its edges can describe performance under latency. It cannot supply an independent promotion window.

| Method | +15 | +30 | +60 | Mean FSS |
|---|---:|---:|---:|---:|
| Persistence | .62533 | .47135 | .33925 | .47865 |
| Combined | .85045 | .74783 | .56058 | .71962 |
| Rank LK | **.85326** | .75112 | .58130 | .72856 |
| Dual-flow neural | .83146 | **.75742** | **.62251** | **.73713** |

The neural lead over rank averaged .00857. This reversal from March matters more than a single average across unrelated windows. The [rain replay](RAIN.md) also shows mixed results. Compared with the same regional refit, adding neural features raised Brier at +15 and reduced it at +30 and +60. All three intervals included zero. The station benchmark comparison favored the current forecast on average.

## What the network learns

The [NowcastNet study](https://www.nature.com/articles/s41586-023-06184-4) combines physical evolution and learned prediction. We tested a smaller question using existing flow estimates. How well can a network map radar context to the probability of a future echo at each pixel? We did not train a new optical flow estimator or import a pretrained video model. The benchmark measures the projected field. It cannot establish the accuracy of velocity vectors.

The single-flow network uses intensity-based LK transport, its echo and rank estimates and spatial averages at several scales. The dual network adds mask-based transport, disagreement between trajectories, unshifted coverage and the earliest scan sampled upstream. Both use a lead indicator and two ReLU layers with 24 and 12 units. Inputs are quantized to bytes. Both train on local 2025 radar only, with 5,613 issue times, 1,580,640 sampled pixel targets and 45,389 positive labels. Samples are correlated within storms. Each model minimizes pixel cross-entropy. The cutoff optimizes mean FSS on selection. The downstream rain model receives continuous scores.

## Why the long lead needs work

In the [March central region](diagnostics.json) at +60, the network predicted 1,645 wet pixel-times against 7,417 observed. Recall was 5.0% and precision 22.6%. Rank predicted 6,488 with 18.0% recall and 20.6% precision. These are echo metrics in the 16×16 square, separate from the gauge results. The same network's predicted-to-observed area ratio was .818 on selection and .222 in March.

In a [post hoc intervention](area.json) we kept the learned ordering and assigned exactly as many wet pixels as rank LK predicted per map. March +60 FSS rose from .13371 to .28873 and mean FSS rose to .40560, still below rank. Selection fell to .64481. The intervention changes the spatial threshold alone. It leaves every continuous rain predictor unchanged. A next experiment could learn echo area and location separately and compare with rank across sparse and broad storms.

## Reproduce offline

Use a clean worktree, the locked environment and the archived Phase 62 private index, decoded scans, split, selection and confirmation shards and receipt ledger. The code checks the original archive and shard signatures. Later regenerations of Phase 62 with different source signatures cannot substitute for the archived run. Set `data` to its private directory. Keep generated inputs under the ignored `.radar-week/63` directory. Training and charts use isolated uv dependencies. Frozen inference uses the project's existing environment.

```sh
s=research/63-learned-radar
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --locked python -m unittest discover -s "$s"
uv run --locked python "$s/radar_inputs.py" "$data" 7 development selection
uv run --locked --with mlx==0.32.2 python "$s/train.py" "$data"
uv run --locked python "$s/measure.py" "$data" selection 7 --retrained
uv run --locked python "$s/measure.py" "$data" selection 7
uv run --locked python "$s/radar_inputs.py" "$data" 7 confirmation
uv run --locked python "$s/measure.py" "$data" confirmation 7
uv run --locked python "$s/receipts.py" "$data"
uv run --locked python "$s/diagnose.py" "$data"
uv run --locked python "$s/area.py" "$data"
uv run --locked --with plotly==6.8.0 python "$s/chart.py"
```

Training used MLX on Apple silicon. The export check compares NumPy with MLX CPU inference at the same weights. GPU inference showed small numerical differences on the same input. For exact replication use the saved [parameters](arms.json) and omit development preparation, training and the retrained selection command. Selection and confirmation replay outputs go to the private directory. Confirmation always checks the published selection digest. The receipt and diagnostic commands refresh the adjacent aggregate JSON reports. The chart reads the published scores and writes a self-contained comparison.html in the private directory.
