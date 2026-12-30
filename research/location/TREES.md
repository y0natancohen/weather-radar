# Location-aware tree experiments

The training-selected random forest improved Coast Now Brier from 0.106228 to
0.092814. It lost at all three future horizons. Every tree configuration lost to
the serving Coast forecast on mean future Brier. Keep the tree as a research
input. These trials do not support replacing the champion.

## Reproduce

Build the location study's radar, weather, truth and reference caches first.
The extra dependency is scoped to this experiment.

```sh
OMP_NUM_THREADS=1 uv run --locked --with scikit-learn==1.7.2 python research/location/trees.py .radar-week/gps
uv run --locked python -m unittest discover -s research/location -p test_trees.py
```

Two runs took 92 and 18 seconds with varying concurrent workloads. Both
produced byte-identical output. The command atomically writes a private `trees.npz`. It stores the selected model name, issue times,
pixels, benchmark digest, four decision cutoffs and predicted probabilities.
The `p`, `p_coast`, `p_no_station` and `p_delay` arrays have shape [561, 7, 4].
They encode normal inputs, Coast withheld, all gauges withheld, and the
25-minute delay respectively. The `oof` array aligns to `train_issue` with
missing values outside the validation folds.

## Model selection

Pool the four forecast horizons and fit on complete Coast labels with the
shared centered target. Encode horizon minutes, horizon indicators and radar
displacement alongside the raw point, neighborhood, motion and weather inputs.
Exclude every `refit*` field, including the pretrained regional predictions.
A single fit predicts all locations. Scoring below uses only Coast. Distance to
the closest station is constant at Coast during ordinary training, so this
experiment cannot establish transfer to ungauged points.

Use the same four expanding training folds and gap as `gps_model.folds`.
Select by mean of +15, +30 and +60 Brier across out-of-fold predictions.
Fit the selected model's per-horizon F1 cutoffs from the same predictions
with the shared tie rule. Refit on the 1,333 training issues. Score each
setting on the same 561 benchmark issues. The evaluation scores for alternative
settings are diagnostics. They do not select the model.

Forests and extra trees use 192 trees with 40% of features available per split.
Forests require 12 samples per leaf. Extra trees require 4, or 20 for the
smoother variant. Histogram gradient boosting uses 80 fixed iterations at
0.055 learning rate, L2 penalty 6, at most 8 leaves and at least 30 samples per
leaf. The smoother variant limits trees to 4 leaves with at least 60 samples.
Wet-weighted variants double the loss weight on wet rows. The seed is 2407.

| Configuration | Training OOF future | Now | +15 | +30 | +60 | Eval future |
|---|---:|---:|---:|---:|---:|---:|
| Serving reference | — | 0.106228 | 0.091757 | 0.117306 | 0.152167 | 0.120410 |
| Forest, selected | 0.015370 | 0.092814 | 0.098319 | 0.122488 | 0.161250 | 0.127353 |
| Forest, wet ×2 | 0.016601 | 0.091451 | 0.097284 | 0.116828 | 0.149873 | 0.121328 |
| Extra trees | 0.015420 | 0.095156 | 0.101846 | 0.123218 | 0.160396 | 0.128487 |
| Extra trees, wet ×2 | 0.016322 | 0.092223 | 0.101235 | 0.119645 | 0.154372 | 0.125084 |
| Extra trees, smoother | 0.015640 | 0.096666 | 0.098590 | 0.124315 | 0.161753 | 0.128219 |
| Boosting | 0.018178 | 0.094547 | 0.106750 | 0.126732 | 0.166287 | 0.133256 |
| Boosting, wet ×2 | 0.017981 | 0.093405 | 0.108363 | 0.123539 | 0.159182 | 0.130362 |
| Boosting, smoother | 0.018399 | 0.093528 | 0.102345 | 0.124946 | 0.162896 | 0.130063 |

## Station availability

Hold the selected hyperparameters fixed. Rebuild gauge summaries after each
exclusion. All variants retain radar, airport and forecast inputs. Coast still
provides the labels when its observations are withheld as inputs.

| Training inputs | Inference inputs | Now Brier | Future Brier |
|---|---|---:|---:|
| All | All | 0.092814 | 0.127353 |
| All | No Coast | 0.091729 | 0.126066 |
| No Coast | No Coast | 0.092214 | 0.125337 |
| All | No gauges | 0.100113 | 0.132893 |
| No gauges | No gauges | 0.092236 | 0.126124 |
| All | Delayed gauges | 0.092169 | 0.127418 |

## Decisions on the 561 evaluation issues

Wet windows account for 3.13% of eligible training-fold predictions and 25.76%
of evaluation rows across horizons. The training cutoffs have low recall on
Now and +60. Treat these as research diagnostics. Release calibration requires
the separate decision pipeline.

| Horizon | OOF cutoff | Precision | Recall | F1 | Misses | False alarms |
|---|---:|---:|---:|---:|---:|---:|
| Now | 0.728671 | 0.887 | 0.444 | 0.592 | 79 | 8 |
| +15 | 0.279867 | 0.735 | 0.730 | 0.733 | 37 | 36 |
| +30 | 0.360822 | 0.750 | 0.568 | 0.646 | 64 | 28 |
| +60 | 0.570240 | 0.750 | 0.219 | 0.338 | 118 | 11 |
