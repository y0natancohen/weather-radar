# Reproduce Phase 83 without publishing

Use commit `a3e4ebc` for this historical study. It pins the Phase 82 forecast, benchmark and thresholds together.

Use the repository root, Python 3.12 and the project lock. The scientific run uses archived observations only. The scripts never write a production model, activate a policy, or rebuild the official benchmark. Protect the output directory as private. Each replay writes synthetic and actual timestamps into separate fields.

## Inputs

* Q is the private Phase 82 release folder with replayed.npz, fits/forecasts.npz, v2, device comparison files under remote, v83/direct.npz, v83/release/replay.npz, v83/decisions83.json, the archived v7 reference under v83 and coast-benchmark/v3-peak3. See [Phase 82](../82-quarter/RELEASE.md). The historical private v83 label predates this study.
* HISTORY is the [consolidated archive](../coast-history/README.md), SHA-256 `55e1334f4a87246cad23e2c9e1f839032b70121279e54ffdf0ca242ca46fc81e`. It supplies matched issues, regional training rows, gauge context, scans and timing. Its additional issues have no scoring or fitting assignment here.
* CAPTURE contains the two private extracts from the read-only collector query on December 30. Use the archived files. [Station columns](station_archive.py) take exactly the 656 Cutoff fit issue keys as one JSON argument. [Publication query](receipts.py) keeps timestamp and product metadata only. Both saved inputs remain private. A fresh export may change bytes, especially with a different compressor. Validate any new capture separately.
* [Replay checks](occurrence_data.py) pin the replay and decision evidence. They match the official labels and native submission as well as the historical v7 reference. The current benchmark SHA-256 is `5e8667a90d84f7f9a2c18086f6415286219590df435ba2fa98a47c5e64a69d8b`. The old one starts `75ce036a`. The release and direct wet files are byte-identical. For auxiliary files without prior recorded digests, the new hashes pin this run. Semantic checks against the release provide the original identity evidence.

## Run

Use a fresh ignored directory. Each output row identifies its use through the role column where applicable. Benchmark rows determine the official score. Cutoff fit rows provide diagnostic comparisons. The radar step needs local private input paths that match the original Phase 82 environment. The two temporary packages are the same versions used by the earlier studies. Keep Python assertions enabled.

```sh
set -eu
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
R=research/83-occurrence
O=.radar-week/occurrence-rerun
mkdir "$O"
cp "$CAPTURE/receipts.jsonl" "$CAPTURE/jetson-station.json.gz" "$O/"
uv run --offline --locked python "$R/occurrence_data.py" "$Q" "$HISTORY"
uv run --offline --locked python "$R/experts.py" "$Q" "$HISTORY" "$O/experts.npz" "$O/jetson-station.json.gz"
uv run --offline --locked python "$R/extend.py" "$Q" "$HISTORY" "$O/experts.npz" "$O/extend.npz"
uv run --offline --locked python "$R/radar.py" "$Q" "$HISTORY" "$O/radar.npz"
for mode in backward check summary examples; do
  uv run --offline --locked python "$R/radar.py" "$Q" "$HISTORY" "$O/radar.npz" "--$mode"
done
uv run --offline --locked --with scikit-learn==1.9.1 python -W error::RuntimeWarning "$R/occurrence_study.py" "$Q" "$HISTORY" "$O"
uv run --offline --locked python "$R/tables.py" "$O"
cmp "$R/TABLES.md" "$O/TABLES.md"
uv run --offline --locked --with scikit-learn==1.9.1 --with plotly==7.2.0 python "$R/viewer.py" "$Q" "$HISTORY" "$O"
uv run --offline --locked --with scikit-learn==1.9.1 python -m unittest discover -s "$R"
```

Minor numerical platform differences can change fitted coefficients. Investigate any parity failure before using a new run. Check per-key values, inclusive ties and grid projections separately. Never patch cutoffs to absorb an arithmetic difference.

## Private outputs

| File | Interpretation |
|---|---|
| index.html, radar_work/examples.png | Self-contained viewer and four selected cases. Choose an issue role, lead, Heavy+ or brief burst, hit or miss, then verification time. The two filters share 25 of the 182 distinct forecast windows. |
| cases.md, misses.csv, windows.csv | All 56 misses annotated, missed rows and all 3,651 future-anchor rows. Positive shortfall means below cutoff. Gauge sequences and ±30-minute context are depths in mm. Forecast keys use UTC. Publication fields and scan receipts use epoch seconds. Empty fields mean unavailable or inapplicable. |
| targets.csv, episodes.csv, storms.csv | Unique heavy targets, episode sensitivity at four gap lengths and original storm or quiet-day groups. First lead counts only available positive future signals. Episode IDs depend on gap length. |
| arrival.csv, aligned.csv, tolerance.csv | First-signal minus first-onset minutes per issue, matched target or same-issue contrasts, and same-issue lead tolerances. Negative arrival means early. A blank means absent before the timeline ended. |
| strata.csv, distributions.csv | Outcome and call strata, quantiles and probability bands. Means use finite values with their field counts. |
| scores.csv, reliability.csv | Four-anchor, future, nine intermediate and individual lead scores. AP and trapezoidal PR area differ. Each control carries the unchanged Now, so its Now skill is zero. Pooled intermediate controls share the forecast motion path. Log loss floors the realized probability at 1e−15. Undefined statistics stay blank. |
| calls.csv, thresholds.csv | Fixed, transferred and explicitly retrospective oracle decisions. Sweep includes all unique direct probabilities, percentage steps and named policies. Recovered and lost compare with the released calls on the same keys. FP per recovery divides additions by recoveries, independently of removals. |
| paired.csv, omit.csv | Bootstrap endpoint and leave-one-group-out change relative to release. Net counts in these two files are means per issue across three future decisions. Positive recovered_net is favorable. The other outcomes favor negative changes. |
| judge.csv, submissions, experiments.npz, transfer_fits.csv | Official Benchmark judge results, local submissions, wet predictions on all 13 leads and fitted transfer coefficients. Transfer-only Benchmark cells are deliberately NaN. No fit uses those predictions for threshold selection. |
| experts.npz, extend.npz, radar.npz, radar_work/backward.npz | Keyed components and private radar evidence. See [expert](EXPERTS.md), [extension](EXTEND.md) and [radar](RADAR.md) schemas. |

The HTML uses local Plotly with embedded data. It needs no server or external services. Per-issue tables contain public-station observations and private replay metadata. Keep them outside version control.
