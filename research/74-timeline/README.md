# Phase 74 · Five-minute forecast candidate

The proposed v7 predictor keeps the four v6 forecasts. Between them it combines the [Phase 72 spatial flow network](../72-five-minute/SPATIAL.md) with the probabilities that v6 clients would show at that time. The [Phase 73 comparison](../73-motion/README.md) found no reliable reason to replace the equal blend. A fitted global weight scored slightly better on the whole regional test. The fixed blend scored better on confirmed arrivals and avoids fitting a mixture weight.

## From radar to phone

1. Use the same four scans as the anchors. The grid job reuses the combined tracker, patch features and rank and mask velocity fields. It samples both trajectories at the nine additional times. The newest scan precedes issue time by ten minutes, so +5 requires three five-minute motion steps.
2. Run the shared 42-input network at each lead and pixel. Average onset plus continuing rain probability across the three fitted seeds. The standalone tracker choice stays unchanged.
3. Apply the existing Coast adjustment only for the matching issue and pixel. For each intermediate time, interpolate the two final anchor probabilities by elapsed time. Average that estimate and the network probability with equal weights. Keep the raw network output private. Publish one immutable forecast.
4. The two v2 readers reconstruct the four wet classes in proportion to the time-interpolated wet class masses. If both anchors are exactly dry, use their time-weighted conditional shares. This edge case did not occur in the regional evaluation. Use the product and lead-specific threshold only on an exact forecast.
5. The phone displays the current device minute and successive 15-minute steps until the last supported time. At 14:05 on a 13:50 issue, only the 14:35 row changes. At 14:06, Now is 80% of +15 and 20% of the new +20 distribution. The browser never derives an alert from a between-minute estimate.

## Verification

The [decision](decision.json) compares both forecasts on identical eligible rows at each lead. Lower Brier is better. Each lead gets equal weight in the mean. Every outcome uses five complete minute readings from two minutes before the target through two minutes after. Missing windows are excluded. The grid and matched Coast samples overlap at the same gauge. Do not pool them or infer performance across the entire coverage area.

The [regional fit](../72-five-minute/REGIONAL.md) uses 5,460 training issues. The [matched Coast history](../72-five-minute/COAST.md) supplies 1,217 station issues. Rebuild motion from verified radar inputs. Compare Now with the original probabilities and check the 814 shared issues against the spatial bank. Earlier model selection used some of these storms. Only three wet groups contribute to the confirmed regional receipts. The results are retrospective.

| Sample | Issues | Linear | Equal blend | Relative reduction |
|---|---:|---:|---:|---:|
| Regional validation | 2,721 | .012399 | .011753 | 5.21% |
| Regional test | 3,470 | .031234 | .029671 | 5.00% |
| Regional test with confirmed receipts | 801 | .038041 | .037142 | 2.36% |

The original Coast checks reflect how Phase 72 built the anchors. On the 561 v2-centered issues used for calibration, linear Brier was .121191 and the equal blend scored .115978 (4.30% reduction). The receipt-time check required confirmed inputs. On those 656 issues, Brier fell from .044565 to .043079 (3.33%).

The regional test improved at all nine leads. Confirmed regional arrivals lost at +20 and +45. The matched station receipt check lost at +5 (.038654 to .039007) and improved at the other eight leads. The maximum absolute motion probability difference across the 814 shared issues was 2.40 × 10⁻⁸.

On one archived wet example the full local grid took 2.61 seconds and the predictor plus JSON serialization brought the total to 2.85 seconds. The public snapshot used 2,231,943 bytes including 686,223 bytes of intermediate probabilities. These are development machine observations. Jetson runtime, peak memory and the production publication deadline remain unverified for v7.

Use the decision pipeline’s F1-maximizing cutoff with inclusive ties on each product and intermediate lead. Fit it on every eligible out-of-training prediction after comparing Brier. The release thresholds are fitted values, unsuitable for estimating out-of-sample alert performance. The standard Coast promotion command scores +15, +30 and +60 only. Those predictions and their cutoffs stay fixed. CI reproduces their [v6 policy](../unified/thresholds-v6.json) separately and checks the v7 policy against the aggregate decision and the serving fit digest.

## Reproduce

Use the Phase 72 banks recorded in the two manifests. To recreate the original banks use the v6 checkout at `90aebb27106922cece51293549895160678a6200`. Set BANK to the directory containing regional.npz, spatial.npz, trajectories.npz and coast.npz. Use PATCH63 from [the spatial study](../72-five-minute/SPATIAL.md) and V2, RECENT and LATEST from [the station study](../72-five-minute/COAST.md). Keep the inputs, replay and issue records private.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
D=.radar-week/74
R=research/74-timeline
mkdir -p "$D"
uv run --locked python "$R/export.py" "$BANK" "$PATCH63" "$D/motion.json"
cmp "$D/motion.json" serving/timeline_motion.json
uv run --locked python "$R/replay.py" "$BANK" "$V2" "$RECENT" "$LATEST" "$D/replay.npz"
uv run --locked --with scikit-learn==1.9.1 --with pydantic==2.13.5 --with pyarrow==25.0.1 python "$R/decision74.py" --evaluate "$BANK" "$D/replay.npz" > "$D/decision.json"
cmp "$D/decision.json" "$R/decision.json"
uv run --locked python "$R/decision74.py" | cmp - serving/thresholds.json
```

The fit uses the full Phase 72 training interval. The exporter checks every predicted probability against the frozen spatial bank within 1e-8. Different numerical libraries can change the least significant digits. Investigate any changed decision or cutoff before replacing an artifact.

## Activation and rollback

The release controller treats this change as a coordinated migration. Obtain specific approval for the predictor and thresholds, independent review and green CI. Follow the [serving contract](../../serving/UNIFIED.md). Stage a fresh issue in a separate directory and seed the new Worker key. Keep the previous Worker, key, file tree and receipts intact. Verify the actual Jetson deadline and memory usage, both readers, signed-out rendering and a newer scheduled issue before declaring a live release. If a check fails, restore the previous writers, readers, data paths and Worker together. Never relabel an existing issue or run two active predictors.
