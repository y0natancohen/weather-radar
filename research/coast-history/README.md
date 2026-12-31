# Coast observation history · December 30, 2026

Use `history.npz` as the single Coast dataset. It holds one row per UTC issue and retains training, validation, test and replay memberships on that row.

The dataset contains 21,515 issues. Of these, 21,443 have all four targets. The 1,217 matched issues cover 138 future Heavy+ forecasts at 67 distinct times and 69 brief-burst forecasts at 36 distinct times.

The December 30 snapshot adds 8,645 unique issues, 8,598 with all four targets. The [registered benchmark](../coast-benchmark/DECISIONS.md), v7 conversion, model weights and serving configuration stay unchanged. The [next tasks](../../RESEARCH_TODO.md) require separate decisions.

[Historical split](SPLITS.md) · [Issue eligibility and leakage](ELIGIBILITY.md) · [Rainfall and event counts](counts.md) · [Machine-readable coverage and per-lead totals](coverage.json)

Class totals include all observed anchors without design weights. Heavy+ and burst counts cover future leads only. Pairs count issue–lead forecasts. Times count distinct verification timestamps. The regional partition rows describe all observed anchors on issues with at least one original lead in that partition. Use the preserved masks for model evaluation. These selections overlap. Count a UTC issue only once.

## Coverage at 05:40 UTC

| Measure | Original | Consolidated |
|---|---:|---:|
| Unique issues | 12,870 | 21,515 |
| Issues with all four targets | 12,845 | 21,443 |
| Complete issue–lead observations | 51,455 | 85,957 |
| Issue dates in UTC | 309 | 368 |
| Storm groups represented | 89 | 106 |
| Distinct future Heavy+ target times | 295 | 336 |
| Distinct future brief-burst times | 201 | 237 |

The original union runs from October 14, 2024 at 18:10 to December 18, 2026 at 05:20 UTC. Historical backfill extends the first issue to February 5, 2024 at 16:30. New issues extend through December 30 at 05:40. The last issue with four complete targets is 04:10. With four confirmed on-time radar inputs it is 03:55. These are retrospective radar and gauge records. They do not establish that every other predictor was available or that a forecast was published.

| UTC issue window | Scheduled | Before | Four scans | Four scans and four targets | Also on-time radar |
|---|---:|---:|---:|---:|---:|
| Nov 22 22:00 to Dec 30 05:40 | 10,749 | 1,833 | 9,439 | 9,405 | 2,388 |
| Dec 6 21:10 to Dec 12 19:10 | 1,705 | 221 | 1,605 | 1,589 | 221 |
| Dec 18 05:25 to Dec 30 05:40 | 3,460 | 0 | 2,779 | 2,761 | 1,501 |
| Dec 23 05:45 to Dec 30 05:40 | 2,016 | 0 | 1,781 | 1,763 | 950 |

From December 6 at 21:10 to December 12 at 19:10 UTC, 221 issues already existed in Phase 65. The rebuild adds 1,368 complete issues there. Missing or unsupported radar prevents 100 quartets. The Coast gauge lacks December 9 at 13:16–13:35 UTC in both the IMS export and the forward collector. This leaves 16 more issues incomplete. The last week has 235 missing quartets and 18 issues awaiting verification. Its 73 Heavy+ and 41 brief-burst forecasts span only two storm groups. Requiring on-time radar leaves 35 Heavy+ and 21 brief-burst forecasts. Report both populations separately.

## Sources and provenance

* [Phase 65](../65-transitions/panel.py) assembled regional and Coast panels from historical projections, receipt replays and v2 snapshots. Keep the 11,658 regional rows, including the original masks for +15, +30 and +60 and design weights of 1 or 30. The training masks contain 5,460 / 5,456 / 5,456 rows. Validation contains 2,721 at each lead and test contains 3,465 at each lead. Some archived issues have no eligible lead. Keep the 1,333 separate historical Coast training issues and their source fields.
* The 1,217 matched Coast issues have unit weight. Of these, 814 also occur in the regional archive. The [v3 builder](../coast-benchmark/freeze_rate.py) selects the 561 issues eligible for ranking under the [original availability and completeness rules](../coast-benchmark/README.md). Threshold fitting uses 656 eligible issues from the [Phase 70 replay](../72-five-minute/COAST.md), including 87 recovered by extending acquisition. These are roles in the same issue table. Prior inspection limits claims about generalization.
* The Phase 32 file holds 1,739,345 minute-ending gauge values. The combined series contains 1,770,835 observed minutes, including 13,951 wet minutes, from December 1, 2021 at 04:01 through December 30, 2026 at 05:15. IMS and the forward database agree on 3,036 additional readings between the historical archive and the collector. The collector supplies 28,454 readings from December 10 at 11:02. Queries for the days of incomplete historical targets yielded no additional minutes. Early gauge history is sparse. Missing readings remain unknown.
* The Phase 62 index contains 74,812 supported scans. It excludes 533 unsupported products and one ambiguous clock entry. The combined bank holds 81,167 scans from October 31, 2023 at 03:55 through December 30, 2026 at 05:30. It includes 5,295 collector scans, 362 additional Phase 47 images and 698 more IMS scans. The direct download confirmed all 362 Phase 47 additions. The same image bytes recur at 239 additional timestamps. Distinct observation times remain distinct.
* The continuous radar search begins at local midnight November 23. Of 1,232 attempted slots, IMS returned 794 usable images, 338 unsupported products and 100 HTTP 404 responses. The last two probes were beyond the latest scan. Older searches covered the February–March 2025 and February 2026 calendars and isolated holes between runs. They yielded 266 images, 1,927 unsupported products and 275 HTTP 404 responses. Earlier seasons remain sampled. The bank retains all supported scans, with issue features for the original schedules, newly recovered quartets and the continuous recent search. It adds 1,039 earlier and 7,606 recent keys. No new key receives a training or evaluation assignment.

## Measurement and integrity

Use four exact scans at −25, −20, −15 and −10 minutes. The matched design uses 23 Coast fields and two four-field tracking summaries per future lead. The new extraction calls the existing Coast projection, motion kernel, rank LK and combined LK routines. All 47 features match exactly for the 1,217 evaluation issues and the separate 1,304-issue December 18–28 receipt study. The older Coast bank used float32 blur for two local ranks. Its original arrays are retained independently. The maximum difference from the matched implementation on benchmark rows is 5.4 × 10⁻⁸.

Apply [rain_target](../rain_target.py) at Now, +15, +30 and +60. Require five consecutive depths centered on the target. Use the strongest three-minute mean. Dry is zero. Positive values start at Light. Moderate, Heavy and Violent begin at 2.5, 10 and 50 mm/h. A brief burst contains one or two Heavy+ minutes and at least one dry minute. An isolated heavy minute can verify as Moderate. For storm counts use the Phase 62 nearest-tip rule at issue time, within six hours. Split at a gauge gap or more than six hours between tips. Exclude quiet-day IDs. Count distinct target times separately from overlapping forecast pairs.

The builder checks minute alignment, five-minute issue and scan grids, UTC ordering, conflicting measurements, image digests, source checksums, timing and masks. It rejects unexpected revisions. It reconstructs all three source NPZ files byte for byte, then reproduces the historical v7 benchmark in memory. See the [quarter-weight release](../82-quarter/RELEASE.md) for the active reference. The archived v7 SHA-256 is `75ce036afaab2261f601c581d632c3bd7f8b4ee2aa85700660b1f3caee2db8c9`. The original training-only translation and equal weighting of the four leads reproduce the historical v7 benchmark RPS of 0.0653485416. No new comparison or fitting occurs.

## Use the private NPZ

The SHA-256 for this snapshot is `55e1334f4a87246cad23e2c9e1f839032b70121279e54ffdf0ca242ca46fc81e`. Load with NumPy and pickle disabled. Times are UTC epoch seconds unless specified.

| Arrays | Interpretation |
|---|---|
| `issue`, `x`, `timing` | One row per issue, 47 radar predictors. `on_time` confirms every receipt by issue. `late` records a known delay. `archive` means at least one unknown receipt without a known late scan. |
| `y`, `burst`, `storm`, `ticks` | Verification only. Four rate classes in 0–4, three future burst flags, full-series group ID and 65 depths in tenths of mm from −2 to +62. −1 denotes missing depth or class. Filter incomplete outcomes before using flags. |
| `matched_split` | 1 for benchmark scoring, 2 for cutoff fitting, 0 for other issues. Matched mass and original group arrays follow the ordered positive split rows. |
| `regional_index`, `coast_index` | Source row to canonical issue index. Prefixed source arrays retain all fields in source order. Use the original per-lead masks, weights and labels for historical reproduction. |
| `gauge_start`, `gauge_tick`, `gauge_origin`, `gauge_received` | Dense minute grid. Origin bit values 1 historical, 2 IMS, 4 collector and 8 forward. Receipt seconds use −1 for unknown. |
| `scan_time`, `scan_origin`, `scan_received`, `scan_sha256` | Unique supported scan keys with provenance. Read PNG i from `scan_png[scan_start[i]:scan_start[i+1]]`. Accessing the payload decompresses the image bank. |
| `attempt_time`, `attempt_status`, `sources` | IMS recovery results and input fingerprints. |

From the checkout root, set `DATA` to the private NPZ and `REPORT` to a local report directory.

```sh
r=research/coast-history
PYTHONPATH="$r" uv run --locked python - "$DATA" <<'PY'
import sys
from pathlib import Path
import numpy as np
from history import reconstruct, verify
verify(Path(sys.argv[1]))
with np.load(sys.argv[1], allow_pickle=False) as data:
    matched = reconstruct(data, "matched")
    print("Unique issues", len(data["issue"]))
    print("Matched Coast", len(matched["issue"]))
PY
uv run --locked --with plotly==7.2.0 python "$r/coverage_report.py" "$DATA" "$REPORT"
uv run --locked python -m unittest discover -s "$r"
```

Only acquisition and reconstruction require the original source exports. For evaluation, point the [benchmark builder](../coast-benchmark/DECISIONS.md) directly at `history.npz`. To rebuild this snapshot, reuse the saved inputs. Set `ROOT` to the private acquisition directory, `ARCHIVE` to Phase 62 with its original manifest paths, `EXTRA` to Phase 47 scans, `PANELS` to the verified train.npz, eval.npz, v2, recent.gz and latest.gz directory and `COAST` to Phase 65 coast.npz. Keep the source files, caches and outputs outside Git.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --locked python "$r/project47.py" "$ROOT" "$ARCHIVE" "$EXTRA"
uv run --locked python "$r/history.py" "$ROOT" "$ARCHIVE" "$EXTRA" "$PANELS" "$COAST" "$DATA"
```

The original capture ran `export.py` over verified SSH with a read-only SQLite transaction and streamed its output to `ledger.gz`. The local `forward.py ROOT DATABASE` took a bounded gauge copy. `recover.py ROOT ARCHIVE` used the Phase 32 IMS clients with four parallel radar requests, bounded retries and a stop on provider refusal. `check_minutes.py ROOT PANELS COAST` checked incomplete target days. The collection bounds describe this snapshot. A live capture now may yield different data. Preserve the old inputs and use a fresh capture directory for a new study. Projection checkpoints use ordered image digests. Use a fresh feature cache if projection code changes. The builder checks the staged file before publication and rejects a different file at the same destination.
