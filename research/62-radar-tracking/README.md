# Phase 62 · Radar motion and forecast transfer

[Standalone benchmark and champion](TRACKING.md) · [Results](RESULTS.md) · [Radar protocol](PROTOCOL.md) · [Flow and landmarks](VECTORS.md) · [Nine points](LATTICE.md) · [Transitions](TIMING.md) · [Rain transfer](TRANSFER.md)

This worktree contains an offline retrospective experiment. The radar study reads four consecutive five-minute images ending at scan S. The latest image is ten minutes old at nominal issue time. Issue +15, +30 and +60 therefore verify at S+25, +40 and +70. A surface rain label enters only the transfer stage. No process talks to a provider, edits a serving artifact or schedules a job.

## Reproduce

The committed scorecards, source hashes and selection lock record the original run at commit `f9bc991916cd18b811bc5f9094c9b22297d1fb35`. The review revisions isolate reruns and expand input checks. A rerun writes new scorecards and a selection lock under `.radar-week/62/results/`. Compare the selected methods and scores against the committed evidence. The source signatures differ after code changes. The transfer study evaluates the published choice in the committed `freeze.json`.

Use the locked Python environment at the repository root. The official benchmark, historical images, receipt archives and Phase 61 input caches are private. None are test fixtures. The first command below takes a checkout containing the dated IMS images. Use a fresh worktree for another archive. Preserve the original evidence before changing an input.

```sh
s=research/62-radar-tracking
uv sync --locked
uv run --locked python -m unittest discover -s "$s"
uv run --locked python "$s/archive.py" "$archive_root"
uv run --locked python "$s/inventory.py"
uv run --locked python "$s/splits.py"
uv run --locked python "$s/vectors.py" synthetic development selection
uv run --locked python "$s/vectors.py" development selection --dense --arms lk rank smooth
uv run --locked python "$s/replay.py" development --smoke 40
uv run --locked python "$s/replay.py" selection development --workers 4
uv run --locked python "$s/report.py" selection
uv run --locked python "$s/report.py" development
uv run --locked python "$s/audit.py"
uv run --locked python "$s/consensus.py" train
uv run --locked python "$s/vectors.py" confirmation --arms still lk rank guard
uv run --locked python "$s/vectors.py" confirmation --dense --arms lk rank guard
uv run --locked python "$s/uncertainty.py"
uv run --locked python "$s/replay.py" confirmation --workers 4
uv run --locked python "$s/report.py" confirmation
uv run --locked python "$s/timing.py" development selection confirmation
uv run --locked python "$s/consensus.py" evaluate
uv run --locked python "$s/stress.py"
uv run --locked python "$s/latency.py"
uv run --locked python "$s/boundary.py"
uv run --locked python "$s/lattice_check.py" selection
uv run --locked python "$s/lattice_check.py" confirmation
uv run --locked --with plotly==7.2.0 python "$s/atlas.py"
```

See [transfer instructions](TRANSFER.md) for the separate gauge experiment and `consensus.py export`. The [CI workflow](../../.github/workflows/verify.yml) runs deterministic tests without private inputs. The optional Plotly renderer creates a self-contained local atlas at `.radar-week/62/atlas.html`. Review those cases locally. Keep images, browser reports, scan names, observed paths and per-issue scores outside Git.

### Inventory and recovery

- The importer repeats Phase 32 duplicate resolution on the same public radar crop without loading any station settings. It rejects distinct decoded rank arrays at one timestamp. The index hashes original bytes and records clock errors and decoder rejections. It cannot recover missing provenance or scanned revisions absent from that archive. Never derive receipt times from filenames.
- Store decoded 328-square ranks as bytes under the source image hash. An LRU shares frames across adjacent origins. Each worker uses one OpenCV thread. Allow about 10 GB for private artifacts and memory for the contiguous statistics tensor during analysis, about 4.5 GB for the largest block. Many concurrent workers can slow the dense-flow estimator on wet scenes.
- Use one writer per block. A 64-origin shard is renamed atomically. A restart skips completed matching shards and recomputes incomplete ones. Shards contain timestamps, the variant order, forecast hashes, edge flags, masks on the nine public pixels and additive statistics. The signature covers the image index through inventory.json, the split list, replay, motion and scoring code, and the Python lockfile. A different environment or base revision requires a fresh run. Full collection checks the row order, signature, lead support and all target masks. An incompatible shard or failed calculation stops comparison. Rebuild that shard after correcting the input or computation.
- The primary study fixes the candidates in [PROTOCOL.md](PROTOCOL.md). The command order above reproduces the scientific dependencies. In the actual run, deterministic development and selection forecasts shared a queue. Selection finished first. The selection script records [the frozen choices](freeze.json) before confirmation. It rejects an inconsistent lock. The supplemental fit uses only the earlier development scans.
- The tracked CSV files contain every arm at five-minute intervals. The corresponding JSON files contain the three primary horizons with per-zone overlap, intensity errors, paired event intervals and sensitivity checks. Full binned reliability, point counts and individual event deletions remain under `.radar-week/62/{block}.json`. The raw forecast hash covers both coverage and rank before each verifying field is read. A process may already have the same scan cached from another origin. The input function reads only the current quartet.

### Forecast conventions

**Motion.** Vectors use image coordinates in pixels per scan, x east and y south. [pySTEPS Lucas–Kanade](https://pysteps.readthedocs.io/en/stable/generated/pysteps.motion.lucaskanade.dense_lucaskanade.html) extracts sparse displacements, filters outliers and interpolates. The installed implementation returns a zero field when it lacks surviving features. A zero vector alone cannot distinguish calm conditions from lack of texture. The repository clips each component to ±10. A landmark advances through this fixed field. A predicted map instead backtracks destinations and bilinearly samples the latest image. The guard compares forward and reverse estimates. The smoothed arm aligns a prior estimate before averaging. The rank arm repeats tracking on 0–16 ordinal palette ranks normalized to the unit interval.

**Maps.** All arms use the same 66-square domain with eight additional pixels for complete 17-square windows. Coverage is an interpolated echo fraction. At the primary horizons the combined field smooths transported coverage with a four-pixel Gaussian and adds half the advected earlier forecast error with a 15-minute half-life. It carries the transported ordinal rank separately. The adaptive arm uses σ = 0.65 × step capped at nine pixels and no error correction. Five paths average both fields. The matched blur uses the mean squared displacement of a locally straight path as a variance approximation. Curved flows can have different spread. Border replication is a flagged numerical extension outside the input, never evidence of observed clear sky. A separate sensitivity omits cases with a flagged endpoint in any arm. Flags refer to sampled destination centers, excluding ancillary smoothing support.

**Scoring.** Use observed rank ≥1 against forecast coverage ≥0.5 for echo maps. Use rank ≥5 and ≥9 for stronger echoes. Pool hits and squared neighborhood counts over valid issues before computing [Fractions Skill Score](https://pysteps.readthedocs.io/en/stable/generated/pysteps.verification.spatialscores.fss_accum.html) and other ratios. Apply 60% inner-square and 40% ring weights to the resulting scores. Empty overlap denominators stay undefined. Aggregate F1 is a weighted mean of zone F1 values. Forecast coverage enters pixel Brier directly. It need not be calibrated.

### Supplemental checks

1. **Probability blend.** Fit four nonnegative weights summing to one for pure mask motion, rank motion, combined and five paths. Minimize weighted radar pixel Brier per horizon with SciPy SLSQP. Average Gram matrices of eligible half-hourly development cases. The first fit uses storms completed before April 2025 with a 30-minute embargo. Subsequent quarterly fits use earlier 2025 data only. No additional strict development cases survived beyond March. Use equal weights before the first fit. Score on a quarter-hour subset of selection and confirmation. Station summaries commute with this linear combination, so transfer can reuse the four prior arrays.
2. **Uncertainty.** For dense development links, estimate 50th and 90th percentile radii for endpoint error in pixels with order statistic ceil((n+1) × level). Compare a constant radius with one scaled by sqrt(4 + (0.15 × predicted distance)²). Report mean circle area and empirical coverage on later moving links, counting missing predictions as misses. Overlapping tracks and survivor selection preclude a formal coverage guarantee.
3. **Robustness.** The alternate split treats a 24-hour gap in available data as an additional event boundary. It admits more origins without declaring the missing hours clear. Use half-hourly origins and extend verification to 85 minutes. The same-issue latency check instead takes strict confirmation origins on the half hour and withholds the latest 15 minutes of scans. Only issue times with both quartets enter. Paired truth masks must match exactly.
4. **Numerical checks.** The stress run records warning incidence after enabling every occurrence. pySTEPS outlier detection uses local covariance inversions. Its singular-matrix branch assigns zero Mahalanobis distance. Warnings remain visible and nonfinite maps fail scoring. A 100-issue audit checks finite vectors, clipping and runtime under contention. Ten replays check forecast digests and sufficient statistics. A simulated partial write tests restart and a changed signature tests refusal.

## Mutation tests

Run the code-review skill's cold mutation gate on Linux. On macOS, forked workers crashed in OpenCV even with a one-thread test setting. The unittest suite above does not use mutmut.

Stage new files first. From the repository root, pass the path to the skill's `mutate-changed` executable and the PR base.

```sh
research/62-radar-tracking/mutate.sh "$gate" origin/main
```

The script replays the tracked diff in a disposable worktree. It adds Phase 62 to the existing mutation targets and pytest selection there. This keeps the release manifest unchanged. The root mutation command alone covers only the older studies. Review survivors, missing tests and abnormal exits separately.

On success the script removes its worktree. If the gate fails, it prints the worktree path and cleanup command. Inspect `mutants/` there and run `uv run --locked mutmut show "$id"` for a reported mutation. Save the evidence before cleanup.
