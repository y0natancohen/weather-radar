# One multisource forecast at each GPS location

[Results](RESULTS.md) · [Plan](PLAN.md) · [Radar](RADAR.md) · [Weather](WEATHER.md) · [Truth](TRUTH.md) · [Trees](TREES.md) · [Research priorities](../../RESEARCH_TODO.md)

This is an offline comparison. Keep the current serving configuration. The complete predictor takes one prepared issue and computes all 3,844 cells once. Readers can look up any supported GPS point without contacting a provider. The best retrospective combination also needs two expert forecasts. The whole-grid replay omits binary alerts for this combination because its release calibration remains unverified.

## Reproduce

Use the locked Python environment. Set `V2` to the benchmark directory and `GAUGES` to the private Phase 44 packet directory. Follow [the inventory instructions](TRUTH.md#reproduction) to stage the eleven monthly packets. Keep all private inputs, intermediate panels, models and issue-level predictions under ignored paths. Start with an empty run directory to avoid mixing caches from different code revisions. Stop on any failure and rebuild the affected stage and its dependents.

```sh
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
s=research/location
out=.radar-week/gps
mkdir -p "$out"
uv run --locked python "$s/ground_gps.py" "$V2" "$GAUGES" > "$out/inventory.json"
diff -u "$s/inventory.json" "$out/inventory.json"
uv run --locked python "$s/radar_gps.py" "$V2" "$out/radar.npz"
uv run --locked python "$s/packet_features.py" "$V2" "$out"
uv run --locked python "$s/reference.py" "$V2" "$out/reference.npz"
uv run --locked --with scikit-learn==1.7.2 python "$s/trees.py" "$out"
uv run --locked python "$s/gps_study.py" "$out"
uv run --locked python "$s/location_predictor.py" "$V2" "$out"
uv run --locked --with scikit-learn==1.7.2 python "$s/joint_replay.py" "$V2" "$out"
for file in predictions joint; do
  uv run --locked python research/coast-benchmark/score.py --data "$(dirname "$V2")" --version v2-centered --candidate "$out/$file.csv"
done
uv run --locked python -m unittest discover -s research/location
```

The registered scorer reports the historical Phase 51 reference. The comparison in `gps_study.py` also verifies the current Coast motion submission, its hash, centered labels, issue keys and current regional controls. Keep those distinct. The two CSV digests refer to uncompressed submissions. Scientific libraries can differ at floating-point precision across hosts. Compare probabilities numerically before explaining a digest change.

## Model design

All four projected horizons use the same scans ending ten minutes before issue. The model can use the whole trajectory at issue time. It combines values and square roots of local and averaged radar fields with their mean, maximum and projected Now values across leads. Ridge-regularized softmax experts share coefficients across horizons and include lead indicators. The training fold determines the mean and standard deviation. Standardized features clip at six standard deviations. The objective repeats each wet example twice or three times for the selected trajectory experts. This weighting can change probability calibration.

The trajectory predictor averages four radar and airport experts for 90% of its probability. At Now, +15 and +30 it combines two radar feature sets with and without airport data. At +60 it uses four radar sets with airport data and higher positive weight. The other 10% averages four perspectives using all weather, selected humidity and rain inputs, numerical forecasts or station rainfall. Every cell uses this recipe. An explicitly unavailable weather group contributes zero after standardization. Malformed required packets raise. On wet training windows a separate regularized classifier learns four intensity shares from local radar and horizon. Multiplication by wet probability yields five normalized classes including dry.

The initial point, neighborhood and source ablations also test a learned stack. Its constrained least-squares weights use only earlier out-of-fold predictions, with a 10% equal-weight floor across the stack. The first fold uses equal weights. These controls are separate from the selected trajectory mixture. The [tree search](TREES.md) uses an earlier-only selection score. The final combined experiment mixes the selected forest with the trajectory probability. For future leads it adds a fraction of the difference between the Coast expert and the combined model at Coast, multiplied by a Gaussian of distance in radar pixels. The correction clips to the probability range and preserves local conditional intensity shares. No Coast predictor enters the strict station exclusion runs.

## Validation

Train on 1,333 earlier issues and verify on 561 benchmark issues. All supervised fits use Coast labels. Four chronological validation blocks start on January 6, February 3, April 1 and December 20 of 2025 UTC. End training at least a day before the block after allowing for the latest +62 minute reading. Use identical splits across all leads. Fit F1 thresholds on pooled out-of-fold predictions with the repository's inclusive tie rule. The first fold uses 223 training issues. The next 24 issues fall in its gap. Of 4,343 eligible out-of-fold windows, 136 are wet. Exclude missing targets. The historical Phase 58 and Phase 59 refit fields enter comparison controls only.

The 135-entry screen includes 44 weighted point and source controls, four averages, 72 trajectory experts, three averages and twelve mixtures. Each array in `results.json` under `sweep` gives Brier at Now, +15, +30, +60 and the equal-lead future average. These are related comparisons on the same nine dates. The exploration used those results to choose architectures and weights. It provides no blind estimate of generalization. The date bootstrap resamples whole UTC dates with replacement 5,000 times. It does not correct selection bias. The decision diagnostic checks whether any cutoff on this same panel can reduce both error counts. It exports no such cutoff.
