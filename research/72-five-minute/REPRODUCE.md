# Reproduce the five-minute comparison

Run from the weather repository root on Python 3.12. The original code baseline is 56a294d. The private radar banks require local access. Keep the raw forecasts, arrays, per-issue Parquet files, job logs and tracking database in the ignored .radar-week directory. Only aggregate results belong in the study directory. The manifest version is the checkout HEAD at replay time. The individual source hashes identify the exact files used, including any changes pending commit. The read-only export script runs on Python 3.6 on the ledger host. Run the evaluation itself on Python 3.12.

1. Set the paths in the [regional instructions](REGIONAL.md), build regional.npz and check its model and label joins.
2. Follow the [spatial instructions](SPATIAL.md) to extract trajectories.npz and fit spatial.npz. Both standalone and shared forecasts reuse the original four scans.
3. Build coast.npz using the [matched instructions](COAST.md).
4. Use the saved issued.gz for exact reproduction of the latest archive check. For a later comparison, stream [export72.py](export72.py) through a verified read-only session on the ledger host using Python 3. The script exports one public station's probabilities and gauge revisions from the configured start, with an extraction timestamp and completion marker. Save stdout as issued.gz in a separate run directory. A later extract changes the eligible rows. Avoid overwriting the original.
5. Run the following commands. Prefect starts a temporary local process and MLflow stores metrics and hashes locally. No external experiment service is required.

```sh
set -eu
R=research/72-five-minute
D=.radar-week/72
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
unset PREFECT_API_URL PREFECT_API_KEY
export PREFECT_HOME="$PWD/$D/prefect" PREFECT_SERVER_ANALYTICS_ENABLED=false
export PREFECT_SERVER_ALLOW_EPHEMERAL_MODE=true PREFECT_SERVER_EPHEMERAL_STARTUP_TIMEOUT_SECONDS=120
export MLFLOW_ALLOW_FILE_STORE=true MLFLOW_DISABLE_TELEMETRY=true MLFLOW_DISABLE_AGENT_HINT=true
uv run --locked --with scikit-learn==1.9.1 --with pydantic==2.13.5 --with pyarrow==25.0.1 \
  python -m pytest -q "$R"
uv run --locked --with scikit-learn==1.9.1 --with pydantic==2.13.5 --with pyarrow==25.0.1 \
  --with mlflow-skinny==3.19.0 --with prefect==3.9.9 \
  python "$R/evaluate72.py" "$D" regional coast
uv run --locked --with plotly==7.2.0 python "$R/report72.py" "$D" "$D/report.html"
```

The regional job can run by itself without Coast or issued.gz. Each run replaces the named output files, preserves a separate tracking record, and writes input and code hashes. The two aggregate JSON files also support rendering the interactive report without the private inputs. Use the directory containing regional.json and coast.json as the first report argument.

## Reading the files

- Each test Parquet row identifies the issue in UTC seconds, lead, centered class, Now class, split, receipt status, group, weight and forecast probabilities. A −1 label indicates exclusion. Split 1 is development and split 2 is test. The two issued files may contain the same issue if different targets straddle the finalization boundary. Each valid issue and lead enters only one file.
- In each JSON file, fit contains the earlier choices, weights and calibration thresholds. The scores array gives one row per sample, method and lead, plus an equal-lead mean. Delta and interval limits are absolute differences in Brier score from linear interpolation. A negative value favors the alternative. Only selected versus linear is the primary per-lead comparison. The others are diagnostic. Null denotes undefined metrics. The intensity score is available only for methods with a full class distribution.
- The cohorts section includes original-anchor scores and case counts. The rolling view is conditional on a fixed issue age. It gives each displayed target equal weight up to the original +60. The actual delay mechanism can depend on weather, so this exercise cannot estimate the average experience of delayed users.

For the exploratory transfer and shared-weight comparison, run the following after generating the two primary panels and scores. This reads the temporal intersection without fitting on either test panel.

```sh
uv run --locked --with scikit-learn==1.9.1 --with pydantic==2.13.5 \
  python research/72-five-minute/transfer72.py .radar-week/72
```
