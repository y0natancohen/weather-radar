# Phase 70 · Neural rain at +60

**Recommend the neural occurrence model on the grid and 28.895068330204615% regional weight in the matched Coast blend.** The [decision](decision.json) changes only +60. Keep the existing conditional intensity shares in the grid. At the matched station, combine all five probability masses with the same weight before computing conditional shares. Keep v4's matched +15 and +30 probabilities, including the Phase 64 input to +30.

The [regional study](../68-transfer/README.md) identified this challenger after inspection. The regional weights and the matched blend use different training data. The neural fit uses pre-2026 issues and transports echoes 70 minutes from the latest available scan. The frozen v2-centered benchmark sets the new blend weight. All results are retrospective. No forecast uses a future scan or a gauge reading from its verification window.

## Regional decision

Compare wet probabilities at the Coast gauge on exactly the same eligible issues, keeping the original historical sampling weights and adding receipt rows at unit weight. The regional metric measures point accuracy at that location. It cannot establish performance throughout the grid.

| Sample | Issues | Phase 64 Brier | Neural Brier |
|---|---:|---:|---:|
| Original replay | 3,465 | .047974 | .047047 |
| Additional receipts | 86 | .000092 | .000048 |
| Combined | 3,551 | .047327 | .046412 |

At the original validation cutoffs, weighted F1 rose from .4020 to .4304. Precision improved .3002 → .3785 while recall fell .6079 → .4988. Refit the inclusive alert cutoff on 6,272 eligible out-of-training issues, including validation. The resulting grid threshold is .16328606096086296. In the [December replay](../68-transfer/delayed.json), Brier improved .106453 → .096581 on 268 on-time pairs and worsened .136548 → .137327 on 252 late pairs. Omitting one day reversed the on-time gain. [Calibration and uncertainty](../69-regional-release/diagnostics.json) cover the expanded sample. The three-lead regional mean improved .034615 → .034310 from v5. Keep the existing ten-minute scan lag contract.

## Matched Coast decision

The original comparator is the [v4 forecast](../66-coast-transfer/README.md) retained at matched Coast by the short-lead release. The code reproduces the exact frozen v4 submission digest. Compare the primary fixed-weight substitution and a secondary fit of one constant weight by constrained least squares on the 561 benchmark rows. Both must pass the official promotion pipeline and separately improve on v4's frozen equal-lead Brier and its later matched +60 Brier. Among qualifying blends the lower frozen score wins. Keep the original weight on a tie between challengers.

| Matched +60 model | Frozen mean, all leads | Frozen +60 | First 569 | Original later 276 | All 655 | Later 362 |
|---|---:|---:|---:|---:|---:|---:|
| v4 | .118557 | .150456 | .063225 | .102081 | .055084 | .078120 |
| Neural, 26.42% | .118462 | .150171 | .062881 | .100757 | .054777 | .077095 |
| Neural, 28.90% | .118457 | .150156 | .062686 | .100466 | .054598 | .076857 |

There were 48 wet targets in 655 matched issues. The [paired diagnostics](results.json) show the refit improved Brier for the 35 onsets (.384416 → .353667) and worsened it for the 13 continuing windows (.321505 → .334840). Mean ranked probability score improved .036958 → .036811. Some issues lack a verified Now label and can only enter the overall comparison. The 95% interval from 5,000 paired UTC issue-date draws spans zero (−.003636 to +.001703). Omitting December 16 reverses the gain. A small difference between the fitted and original weights does not establish a unique optimum.

The earlier-only F1 cutoff uses issues whose last label precedes the six-hour dry gap. The later partition starts December 15 at 06:00 UTC. On its 362 issues the new cutoff reduced false alarms from 104 to 80 with two misses for each model. F1 rose from .4176 to .4810. For release, the inclusive threshold fitted on all 655 eligible predictions is .39052715096511903. At each model's full refit, false alarms stayed at 43, misses increased from 16 to 17, and F1 fell from .5203 to .5082. These refit counts describe calibration. Brier ranks probabilities.

## Coverage and evidence

Use five complete minute totals centered on the target. The last 86 additional issues have strict radar receipts and a same-issue motion forecast. All 86 verified dry. They overlap 28 of the 67 issues in the earlier +30 supplement. The remaining 39 lack a paired forecast in this strict replay. Do not manufacture missing inputs or add the supplement a second time. The earlier +30 threshold stays in the parent policy.

[lead60.npz](lead60.npz) holds public-gauge feature vectors, unrounded probabilities and the new verification data. [decision70.py](decision70.py) checks the neural fit, reconstruction, Phase 64 archive, original scores, v4 submission, matched populations and policy. It reconstructs the matched archive from the checked-in motion forecast, observed minutes and new rows. The generated CSV and compressed promotion archive stay in the ignored output directory.

## Reproduce

Use the Phase 68 private panel D, frozen v2-centered directory V2, and Phase 69 replay outputs FROZEN and LATEST. Generate both replay files with the short-lead revision to preserve the comparison against its +60 reference. Run the offline replay in a clean checkout, since it regenerates the compact evidence. The chosen submission is in OUT. The other challenger uses its own subdirectory.

```sh
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
R=research/70-dual-hour
OUT=.radar-week/70
uv run --locked python "$R/verify_grid.py" "$V2" "$FROZEN"
uv run --locked python "$R/evaluate.py" --panel "$D" --data "$V2" \
  --frozen "$FROZEN" --latest "$LATEST" --output "$OUT"
uv run --locked python research/coast-benchmark/promote.py --data "$(dirname "$V2")" \
  --candidate "$OUT/predictions.csv" --archive "$OUT/later.json.gz" --output "$OUT/decision"
```

The CI replay uses only checked-in data.

```sh
uv run --locked python -m unittest discover -s research/70-dual-hour
uv run --locked python research/70-dual-hour/decision70.py | cmp - serving/thresholds.json
```
