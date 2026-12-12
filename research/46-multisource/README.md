# Multisource Coast gauge replay

See [design](PROTOCOL.md), [execution rules](ASSESSMENT.md), [Coast radar and gauge inputs](base-notes.md), and [surface observations](surface-notes.md). The radar, station and satellite buffers are local derived caches. Model fitting and scoring can run without fetching additional data once the local feature arrays are assembled.

Use the locked project environment to build the base panel from the project's existing archived scans. The evaluator adds a research-only scikit-learn installation through uv. Limiting numerical libraries to one thread avoids oversubscription.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
r=research/46-multisource
uv run --locked python "$r/base.py"
uv run --locked python "$r/satellite.py" --hours 6 --heldout-hours 1
run46() { uv run --locked --with scikit-learn==1.7.2 python "$@"; }
run46 "$r/evaluate.py" assemble /tmp/weather46-base.npz --output /tmp/weather46-normal.npz
run46 "$r/inventory.py" /tmp/weather46-normal.npz
run46 "$r/evaluate.py" selection /tmp/weather46-normal.npz
run46 "$r/evaluate.py" confirmation /tmp/weather46-normal.npz
run46 "$r/evaluate.py" assemble /tmp/weather46-base.npz --delayed --output /tmp/weather46-delayed.npz
run46 "$r/evaluate.py" confirmation /tmp/weather46-normal.npz --lagged /tmp/weather46-delayed.npz --prefix delayed
run46 "$r/summarize.py"
run46 -m unittest discover -s "$r"
~~~

The selection file freezes the learner and per-lead choice. Score other confirmation rows for diagnostics. Comparisons reuse historical calendars and do not change a serving model or prospective trial.

To generate the standalone interactive score chart, run `uv run --locked --with plotly==6.3.0 python research/46-multisource/chart.py /tmp/weather46-chart.html`. Its colors show percentage improvement in RPS and its hover text shows the absolute scores and input coverage.
