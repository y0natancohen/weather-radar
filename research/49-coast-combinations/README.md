# Replay the Coast champion combinations

[Results](RESULTS.md) · [Protocol and selection rule](PROTOCOL.md)

Use the signed phase 47 serving fit in this checkout and the same observations used by the [phase 48 experiment suite](../48-source-roles/README.md). Keep its panel at `.radar-week/47/panel.npz` and its saved official and personal observations under `.radar-week/48/e10/`. The [phase 46 archive](../46-multisource/README.md) supplies the published peak-model probabilities for February and November–December. March and December 7–8 additionally require the original radar collection and the supplemental scans from phase 47.

Set `ORIGINAL_RADAR` to the archived radar collection directory and `SUPPLEMENTAL_RADAR` to the phase 47 scans directory. The reconstruction inventories timestamped PNG files recursively and checks the frozen reference fit against 240 archived predictions before writing either new panel.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
r=research/49-coast-combinations
archive=/tmp/weather46-normal.npz
run49() { uv run --locked --with scikit-learn==1.7.2 python "$@"; }

run49 "$r/experts.py"
run49 "$r/study.py" select --archive "$archive"
run49 "$r/extra_reference.py" --original-radar "$ORIGINAL_RADAR" \
    --supplemental-radar "$SUPPLEMENTAL_RADAR" --archived-reference "$archive"
run49 "$r/new_sources.py"
run49 "$r/study.py" confirm --archive "$archive"
run49 "$r/diagnostics.py" --archive "$archive"
run49 -m unittest discover -s "$r"
uv run --locked --with plotly==6.3.0 python "$r/chart.py"
~~~

`selection.json` stores the parameters fitted in February and the out-of-fold selection scores. `scores.json` stores the later evaluations, coverage, by-lead results and gauge controls. `diagnostics.json` stores the secondary group omissions and the active dry/wet scores. The forecasts, source packets and offline interactive chart stay under `.radar-week/`. Input histories use the original studies' assumed arrival delays. A retrospective replay cannot verify actual receipt times at every historical issue.

To regenerate the promoted parameter bundle from the frozen fits, pass `--export-blend "$r/coast-blend.json.gz"` to the expert runner after generating the February selection file. Run `run49 "$r/serving_parity.py"` to compare the dependency-free scorer with the archived expert predictions.
