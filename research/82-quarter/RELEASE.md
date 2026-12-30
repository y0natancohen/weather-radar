# Quarter-weight promotion

Use `quarter82_spatial` as the single champion. The [serving replay](README.md) scored 0.06421029 against translated v7 at 0.06534854 on the same 561 issues. Cutoff fit RPS fell from 0.02364068 to 0.02242272 on 656 issues. These observations informed research. Brief-burst RPS at +15 rose 8.92% and 9.32% respectively. Keep that diagnostic visible when evaluating the next model.

The public forecast uses Dry, Light, Moderate, Heavy and Violent. At every location the predictor maps the v7 anchors to peak-rate classes. At matched Coast only, the new spatial estimates replace the conditional intensity at +15 and +30. The intermediate leads interpolate the new class masses. Rain probabilities stay unchanged. For the [official reference](../coast-benchmark/DECISIONS.md), keep the keys, labels, previous outcomes, metric and equal anchor weights fixed. Replace the incumbent with its native bars exactly once. The new benchmark SHA-256 is `5e8667a90d84f7f9a2c18086f6415286219590df435ba2fa98a47c5e64a69d8b`.

## Rain decisions

Use the unrounded wet probability and classify equality as rain. Reconstruct regional anchors from their weighted release archives. Refit the [nine intermediate leads](../74-timeline/README.md) on each product's original eligible panel. The occurrence event is identical for the old and new intensity targets because any positive minute in a complete five-minute window enters at least one three-minute mean. Those cutoffs all reproduced. Now always uses the grid cutoff of 11.3064%.

Fit matched Coast future anchors on all 656 eligible cutoff fit issues, after the last benchmark verification minute. [Direct wet values](cutoffs.json) reproduced the reviewed anchor decisions. The following F1 scores measure fit, with no claim of generalization.

| Coast lead | Old cutoff | Release cutoff | Old F1 | Release F1 |
|---|---:|---:|---:|---:|
| +15 | 57.4860% | 55.2275% | .7521 | .7705 |
| +30 | 45.2153% | 45.2153% | .6866 | .6866 |
| +60 | 39.0527% | 39.0527% | .5082 | .5082 |

At +15, hits rose from 44 to 47 and false alarms from 15 to 17. At +30 the stored cutoff changed by about 1.1 × 10⁻¹⁶ without changing a fitted call. Never derive the production signal by rounding the displayed percent or subtracting the dry bar from one.

## Jetson and deployment

The native publisher replayed 21 selected Jetson grids. The native and local readers agreed on all 273 decisions using identical grids. The maximum absolute class probability difference was 1.12 × 10⁻¹⁶ or less. All 25 cutoffs passed at equality and at the immediately adjacent floats. The new policy changed one +15 call on these grids. Comparing independently rebuilt radar fields still changed five calls at +25, +30, +35, +45 and +55. Both predictors share those differences. These deliberately selected near-cutoff cases cannot estimate production frequency.

Stage the verified merged revision with a fresh issue. Keep the prior schedule, private files, receipt and Worker version for rollback. Seed `champion-quarter82`, switch the Worker and private reader together under writer locks and check the new issue. Require a newer scheduled archive, an identical public projection digest, public and private reader agreement and a signed-out browser check. If verification fails, restore the prior Worker and schedule, reader and saved files. Preserve archive history and require a newer v7 issue. Never publish two versions of one issue.

## Reproduce

Use the original private [replay inputs](README.md#reproduce) and a new ignored output directory. The historical comparison requires the pre-promotion commit. On the release revision run the following commands. Retain the old benchmark separately.

```sh
set -eu
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=.radar-week
out="$d/release82"
mkdir "$out"
r=research/82-quarter
b=research/coast-benchmark
uv run --locked python "$r/replay82.py" "$d/eval.npz" "$d/v2" "$d/recent.gz" "$d/latest.gz" "$out/replay.npz"
uv run --locked python "$r/release82.py" "$d/eval.npz" "$out/replay.npz" "$out/native.json" > "$out/fit.json"
cmp "$out/fit.json" "$r/cutoffs.json"
uv run --locked python "$b/freeze_rate.py" "$d/eval.npz" --incumbent "$out/native.json" --data "$out"
uv run --locked python "$b/rps_score.py" "$out/native.json" --data "$out"
uv run --locked python research/74-timeline/decision74.py | cmp - serving/thresholds.json
```

Expect a tie and HOLD on self-comparison. Replay the regional anchor commands in the verification workflow and the [Phase 74 refit](../74-timeline/README.md) to check the underlying historical evidence. A different numerical platform can produce different last bits. Investigate any digest mismatch before changing the reference.
