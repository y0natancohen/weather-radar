# Replaying the ten source-role experiments

[Findings and score tables](RESULTS.md) · [Experiment definitions](PROTOCOL.md) · [Matched contrast data](comparisons.json)

Each numbered script runs one experiment, fits its own models and writes its adjacent JSON result. Each experiment was assigned to a separate GPT‑6.2 Sol subagent. The scripts share phase 47's public-station inventory, acquisition clock and feature extraction. The five main gauges are Tel Aviv Coast, Hakfar Hayarok, Bet Dagan, Ashdod Port and Hadera Port. Coordinate features and lead are common predictors in the standard tree arms. Experiment 4 removes absolute coordinates for transfer.

## Data

The worktree-local `.radar-week/47/panel.npz` is the frozen phase 47 panel. Its SHA-256 is `bc11661d1d5ea5f26611998f57617ba058ecfd29b3d5d2e5ddafc2ff615081d6`. Copy it from the phase 47 worktree or rebuild it with [the original instructions](../47-gauge-fusion/README.md). Keep the file under that relative path. The panel and raw observations are excluded from Git. The earlier study's archived aggregate scores are tracked and used for reproduction checks.

Experiment 10 also needs local personal-station tables and a coastal minute-gauge packet under `.radar-week/48/e10/`. All 40 study-time packet fingerprints are recorded in [its result](e10.json). Its `--acquire` option fetches missing packets through the public station dashboards and IMS endpoint. It requires the `agent-browser` executable. Historical external pages may change. The complete study-time cache is present in the research worktree.

## Run

Use the locked Python environment with the research-only scikit-learn version and a single numerical thread. Run from the repository root.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
r=research/48-source-roles
run48() { uv run --locked --with scikit-learn==1.7.2 python "$@"; }
for n in 01 02 03 04 05 06 07 08 09 10; do
  run48 "$r/e$n.py" || exit 1
done
run48 "$r/source_families.py"
run48 "$r/station_labels.py"
run48 "$r/compare.py"
run48 -m unittest discover -s "$r"
uv run --locked --with plotly==6.3.0 python "$r/chart.py"
~~~

If the additional packets are missing, run `run48 "$r/e10.py" --acquire` before the loop. The chart is a single offline HTML file in `.radar-week/48/source-roles.html`. It switches between active weather and the full verified schedule. The contrast file reports the actual comparator and candidate for each row. Its gain is reference Brier minus candidate Brier.

A full second run reproduced all ten numbered result files byte for byte. Twelve unit tests passed across the source-role, gauge-fusion, multisource and peak-target suites.

## Reading the scores

- **Known site, full.** Use the verifying station's historical labels during training and its eligible past readings during inference.
- **Known site, hidden.** Retain the same fitted model, and remove the station's measurements at inference before deriving features.
- **Strict holdout.** Fit a separate model per destination with that station absent from training labels and all gauge-derived and surface inputs. Radar and satellite remain eligible at the destination. Verification uses its later observed rain.
- **Source-family diagnostic.** Refit without a family to assess adding those predictors to a newly trained tree. Separately mask that family in the original tree to test a feed outage.
- **Station-label diagnostic.** Remove a destination's historical labels while retaining all source histories at training, then evaluate with and without the local feed. The training sample budget stays constant. Sampling from the newly eligible rows changes the composition of training.
- **Different populations.** Scores on the 12 new municipal gauges cover December 7–9. Scores using personal labels verify 15-minute outcomes at two official sites on December 7–8. Compare models within each panel. New storm data would provide a prospective test.
