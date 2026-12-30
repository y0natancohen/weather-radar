# Phase 70 · Neural rain at +60

**V6 uses the neural occurrence model on the grid and 28.895068330204615% regional weight in the matched Coast blend.** The [decision](decision.json) changes only +60. Keep the existing conditional intensity shares in the grid. At the matched station, combine all five probability masses with the same weight before computing conditional shares. Keep v4's matched +15 and +30 probabilities, including the Phase 64 input to +30.

The [regional study](../68-transfer/README.md) identified this challenger after inspection. The regional weights and the matched blend use different training data. The neural fit uses pre-2026 issues and transports echoes 70 minutes from the latest available scan. The registered v2-centered benchmark sets the new blend weight. All results are retrospective. No forecast uses a future scan or a gauge reading from its verification window.

[Release evidence and follow-up studies](COMPLETION.md)

## Regional decision

Compare wet probabilities at the Coast gauge on exactly the same eligible issues, keeping the original historical sampling weights and adding receipt rows at unit weight. The regional metric measures point accuracy at that location. It cannot establish performance throughout the grid.

| Sample | Issues | Phase 64 Brier | Neural Brier |
|---|---:|---:|---:|
| Original replay | 3,465 | .047974 | .047047 |
| Additional receipts | 91 | .000235 | .000634 |
| Combined | 3,556 | .047292 | .046384 |

The 91 added targets all verified dry. The neural model did **worse** on these additions. Restricting the extension to issues after the last raw forecast in the earlier export would have omitted five completed labels and shown .000092 → .000048 on 86 targets. On one of the five recovered targets the two forecasts assigned 10.3% and 20.8% to rain. Only the latter crossed the new grid cutoff.

At the original validation cutoffs, weighted F1 rose from .4020 to .4304. Precision improved .3002 → .3785 while recall fell .6079 → .4988. Refit the inclusive alert cutoff on 6,277 eligible out-of-training issues, including validation. The resulting grid threshold is .16328606096086296. In the [December replay](../68-transfer/delayed.json), Brier improved .106453 → .096581 on 268 on-time pairs and worsened .136548 → .137327 on 252 late pairs. Omitting one day reversed the on-time gain. [Calibration and uncertainty](../69-regional-release/diagnostics.json) cover the expanded sample. The three-lead regional mean improved .034601 → .034298 from v5. Keep the existing ten-minute scan lag contract.

## Matched Coast decision

The original comparator is the [v4 forecast](../66-coast-transfer/README.md) retained at matched Coast by the short-lead release. The code reproduces the exact reference v4 submission digest. Compare the primary fixed-weight substitution and a secondary fit of one constant weight by constrained least squares on the 561 benchmark rows. Both must pass the official promotion pipeline and separately improve on v4's benchmark equal-lead Brier and its matched receipt +60 Brier. Among qualifying blends the lower benchmark score wins. Keep the original weight on a tie between challengers.

| Matched +60 model | Benchmark mean, all leads | Benchmark +60 | First 569 | Original holdout 276 | All 656 | Holdout 363 |
|---|---:|---:|---:|---:|---:|---:|
| v4 | .118557 | .150456 | .063225 | .102081 | .055004 | .077912 |
| Neural, 26.42% | .118462 | .150171 | .062881 | .100757 | .054703 | .076900 |
| Neural, 28.90% | .118457 | .150156 | .062686 | .100466 | .054526 | .076665 |

The 656 receipt-eligible issues included 48 wet +60 targets. The [paired diagnostics](results.json) show the refit improved Brier for the 35 onsets (.384416 → .353667) and worsened it for the 13 continuing windows (.321505 → .334840). Mean ranked probability score improved .036904 → .036759. Some issues lack a verified Now label and can only enter the overall comparison. The 95% interval from 5,000 paired UTC issue-date draws spans zero (−.003636 to +.001711). Omitting December 16 reverses the gain. A small difference between the fitted and original weights does not establish a unique optimum.

The earlier-only F1 cutoff uses issues whose last label precedes the six-hour dry gap. The holdout partition starts December 15 at 06:00 UTC. On its 363 issues the new cutoff reduced false alarms from 104 to 80 with two misses for each model. F1 rose from .4176 to .4810. For release, the inclusive threshold fitted on all 656 eligible predictions is .39052715096511903. At each model's full refit, false alarms stayed at 43, misses increased from 16 to 17, and F1 fell from .5203 to .5082. These refit counts describe calibration. Brier ranks probabilities.

## Coverage and evidence

Start after the last labeled Phase 64 +60 issue (Unix second 1797490500). This includes forecasts whose verification windows closed after the original export. Of 97 issues with four timely scans, 91 had all five centered minute readings at +60. Exclude the six incomplete targets from both models. Four complete targets lacked matching station predictions, leaving 87 additions to the original 569 matched pairs.

The 87 additions overlap 28 of the 67 issues in the [v4 +30 supplement](../66-coast-transfer/README.md). The remaining 39 lack timely radar for this replay. Count each issue once and keep the matched +30 cutoff from the parent policy.

[lead60.npz](lead60.npz) holds public-gauge feature vectors, unrounded probabilities and the new verification data. [decision70.py](decision70.py) checks the neural fit, reconstruction, Phase 64 archive, original scores, v4 submission, matched eligibility and policy. It reconstructs the matched archive from the checked-in motion forecast, observed minutes and new rows. The generated CSV and compressed promotion archive stay in the ignored output directory.

## Reproduce

Use the Phase 68 private panel D, registered v2-centered directory V2, and Phase 69 replay outputs BENCHMARK and LATEST. Generate both replay files with the short-lead revision to preserve the comparison against its +60 reference. Run the offline replay in a clean checkout, since it regenerates the compact evidence. The chosen submission is in OUT. The other challenger uses its own subdirectory.

```sh
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
R=research/70-dual-hour
OUT=.radar-week/70
uv run --locked python "$R/verify_grid.py" "$V2" "$BENCHMARK"
uv run --locked python "$R/evaluate.py" --panel "$D" --data "$V2" \
  --benchmark "$BENCHMARK" --latest "$LATEST" --output "$OUT"
uv run --locked python research/coast-benchmark/promote.py --data "$(dirname "$V2")" \
  --candidate "$OUT/predictions.csv" --archive "$OUT/receipt.json.gz" --output "$OUT/decision"
```

The CI replay uses only checked-in data.

```sh
uv run --locked python -m unittest discover -s research/70-dual-hour
uv run --locked python research/70-dual-hour/decision70.py | cmp - serving/thresholds.json
```
