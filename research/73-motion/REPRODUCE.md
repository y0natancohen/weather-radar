# Reproduce Phase 73

Run from the weather repository root at baseline 56a294d with the Phase 72 and 73 research files present. Keep raw radar, gauge readings, weights, private forecasts and local tracking outputs under ignored directories. Use a clean run directory when inputs change. The experiment does not require live access or changes to any service.

## View the results without private inputs

Run these commands from the repository root. They read the saved aggregate results and produce interactive HTML files that work offline.

```sh
mkdir -p .radar-week/reports
uv run --locked --with plotly==7.2.0 python research/72-five-minute/report72.py research/72-five-minute .radar-week/reports/rain.html
uv run --locked --with plotly==7.2.0 python research/73-motion/report73.py research/73-motion .radar-week/reports/motion.html
```

## Refit from the private archives

1. Follow [Phase 72](../72-five-minute/REPRODUCE.md) to obtain the regional and matched panels, motion trajectories and spatial forecasts. The inputs for this replay match the saved [regional manifest](../72-five-minute/regional-manifest.json). The additional issued archive check from Phase 72 is separate.
2. Set the local paths described in [FIELDS.md](FIELDS.md) and run its extraction. Follow [DUAL.md](DUAL.md) for radar training and projection. Use the same output directory for both. The accelerator training step used Apple MLX. Run [ECHO.md](ECHO.md) to regenerate the radar comparison from the saved receipt calendar.
3. Set P to the private Phase 63 rain patches.npz described in [SPATIAL.md](../72-five-minute/SPATIAL.md). Run the commands below. They use complete fields. The original run fitted several models on the training prefix while the remaining radar inputs were processing. The full run checked the training hashes before using those fits.
4. Run the separate history check after the main comparison. It restores the 956 early issues for input sets that use no additional learned echo field. Its results cannot change the primary choice. The final step uses Prefect and MLflow locally to record aggregate results, input contrasts and hashes. Forecast scoring runs directly in Python.

```sh
set -eu
R=research/73-motion
D=.radar-week/73
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
unset PREFECT_API_URL PREFECT_API_KEY
export PREFECT_HOME="$PWD/$D/prefect" PREFECT_SERVER_ANALYTICS_ENABLED=false
export PREFECT_SERVER_ALLOW_EPHEMERAL_MODE=true PREFECT_SERVER_EPHEMERAL_STARTUP_TIMEOUT_SECONDS=120
export MLFLOW_ALLOW_FILE_STORE=true MLFLOW_DISABLE_TELEMETRY=true MLFLOW_DISABLE_AGENT_HINT=true
uv run --locked python "$R/rain73.py" "$D" "$P" \
  matched72 stationary rankwarp rank mask champ champ_flow champ_warped champ_flow_warped \
  champ_frozen champ_flow_frozen champ_warped_frozen champ_flow_warped_frozen \
  champ_dense champ_flow_dense champ_warped_dense champ_flow_warped_dense
uv run --locked --with scikit-learn==1.9.1 --with pydantic==2.13.5 --with pyarrow==25.0.1 \
  python -m pytest -q "$R"
uv run --locked --with scikit-learn==1.9.1 --with pydantic==2.13.5 --with pyarrow==25.0.1 \
  python "$R/evaluate73.py" "$D"
uv run --locked --with scikit-learn==1.9.1 --with pydantic==2.13.5 --with pyarrow==25.0.1 \
  python "$R/history73.py" "$D" "$P"
uv run --locked --with scikit-learn==1.9.1 --with pydantic==2.13.5 --with pyarrow==25.0.1 \
  --with mlflow-skinny==3.19.0 --with prefect==3.9.9 \
  python "$R/track73.py" "$D"
uv run --locked --with plotly==7.2.0 python "$R/report73.py" "$D" "$D/report.html"
```

## Read the outputs

- `scores.csv.gz` contains 6,300 aggregate records across six overlapping populations, 105 forecasts and ten rows per forecast. `history.csv` has 1,710 records for 57 forecasts on three populations. Each mean gives the nine new leads equal weight. Blank cells indicate an undefined statistic or an inapplicable threshold or interval.
- `selection.json` holds earlier calibration scores, decision cutoffs and fitted rule coefficients. `history.json` holds the exploratory calibration scores. `coverage.json` gives support, observed transitions, anchor performance and simulated fixed-age displays.
- Negative `vs_half72` values favor the challenger. `gain_pct` reverses the sign and expresses the gain relative to the previous blend. Bounds and omitted-group extremes use absolute Brier differences against that blend. `vs_linear` uses interpolation instead. All interval estimates condition on the fitted models and selection. They do not account for searching among many models on the replay.
- `effects.csv` holds differences after adding a single input or changing one implementation, holding the other factors fixed. The mean averages those differences. The best and worst columns show the range of differences across pairs.
- `grid.parquet` and `matched.parquet` stay local and contain row-level probabilities. The manifest identifies input and output versions. Archive encodings and accelerator arithmetic may change across systems. Check numerical agreement against the supplied scores.
